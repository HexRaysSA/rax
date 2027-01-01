//! Every A64 encoding with generated operands: what native code does with one
//! instruction must be what the interpreter does with it.
//!
//! Native code that retires nothing must leave the CPU and its memory unchanged.

use std::collections::BTreeMap;

use super::*;
use crate::aarch64::execute::math::mask_fpcr;
use crate::aarch64::jit::A64_JIT_HOT_THRESHOLD;
use crate::aarch64::jit::compile::without_optimization;
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};
use crate::aarch64::sysregs::SystemRegisters;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

/// Words per encoding, unless `RAX_A64_JIT_SWEEP_WORDS` is set.
const WORDS_PER_ENCODING: u64 = 10;
/// Unaligned accesses fault.
const SCTLR_A: u64 = 1 << 1;
/// Upper limit of the instructions that one native run retires.
const BUDGET: u64 = 64;

/// A word of `encoding`. Many have special operands, and some a wrong fixed bit,
/// which mostly makes them unallocated.
fn sweep_word(encoding: &Encoding, random: &mut Random) -> u32 {
    let word = if random.below(3) == 0 {
        let words = encoding.special_words(random);
        random.pick(&words)
    } else {
        encoding.word(random)
    };
    if random.below(8) == 0 {
        word ^ 1 << random.below(32)
    } else {
        word
    }
}

fn general_register(random: &mut Random) -> u64 {
    const PAGES: [u64; 5] = [
        USER_DATA,
        KERNEL_DATA,
        USER_READ_ONLY,
        STACK + 0x800,
        OTHER_DATA,
    ];
    match random.below(8) {
        0..=2 => random.pick(&PAGES) + random.below(0x100) * 16,
        3 => random.pick(&PAGES) + random.below(0x1000),
        4 => random.below(80),
        5 => random.below(80).wrapping_neg(),
        6 => random.pick(&[
            0,
            u64::MAX,
            1 << 63,
            i64::MAX as u64,
            1 << 31,
            0x7fff_ffff,
            0xffff_ffff,
            0x5555_5555_5555_5555,
        ]),
        _ => random.next(),
    }
}

/// One floating-point value of `bits` bits, mostly a special one.
pub(super) fn element(random: &mut Random, bits: u32) -> u64 {
    let (exponent, fraction) = match bits {
        16 => (5, 10),
        32 => (8, 23),
        _ => (11, 52),
    };
    let ones = (1u64 << exponent) - 1;
    let sign = random.below(2) << (bits - 1);
    let small = random.below(1 << 8);
    let quiet = 1u64 << (fraction - 1);
    sign | match random.below(10) {
        0 => 0,
        1 => ones << fraction,
        2 => ones << fraction | quiet | small,
        3 => ones << fraction | small.max(1),
        4 => small,
        5 => (1 << fraction) - 1,
        6 => (ones - 1) << fraction | ((1 << fraction) - 1),
        7 => (ones >> 1) << fraction,
        8 => ((ones >> 1) + random.below(8)) << fraction | random.next() & ((1 << fraction) - 1),
        _ => random.next() & (u64::MAX >> (64 - bits)) & !(1 << (bits - 1)),
    }
}

fn vector_register(random: &mut Random) -> u128 {
    let bits = random.pick(&[16, 32, 64, 64]);
    let mut value = 0;
    for shift in (0..128).step_by(bits as usize) {
        value |= u128::from(element(random, bits)) << shift;
    }
    value
}

pub(super) fn every_extension() -> ArmFeatures {
    ArmFeatures::armv9_2_base()
        | ArmFeatures::CRYPTO_AES
        | ArmFeatures::CRYPTO_SHA1
        | ArmFeatures::CRYPTO_SHA256
        | ArmFeatures::CRYPTO_SHA512
        | ArmFeatures::CRYPTO_SHA3
        | ArmFeatures::CRYPTO_SM3
        | ArmFeatures::CRYPTO_SM4
        | ArmFeatures::SVE2_AES
        | ArmFeatures::SVE2_SHA3
        | ArmFeatures::SVE2_SM4
        | ArmFeatures::SVE2_BITPERM
        | ArmFeatures::SVE2P1
        | ArmFeatures::SVE_F32MM
        | ArmFeatures::SVE_B16B16
        | ArmFeatures::RCPC
        | ArmFeatures::RCPC2
        | ArmFeatures::RCPC3
        | ArmFeatures::LSE128
        | ArmFeatures::MTE
        | ArmFeatures::MTE2
        | ArmFeatures::MOPS
        | ArmFeatures::HBC
}

/// Permit all vector instructions, including the scalable ones, from EL0.
pub(super) fn permit_vectors(cpu: &mut AArch64Cpu) {
    let registers = &mut cpu.sysregs;
    // CPACR_EL1.{ZEN, FPEN, SMEN}, then CPTR_EL3.{EZ, ESM}.
    registers.el1.cpacr |= 3 << 16 | 3 << 20 | 3 << 24;
    let cptr_el3 = Aarch64SysRegEncoding::new(3, 6, 1, 1, 2);
    registers
        .impl_defined
        .insert(cptr_el3.encode(), 1 << 8 | 1 << 12);
}

/// A CPU that runs native code or only the interpreter, and its data memory.
pub(super) struct Side {
    pub(super) cpu: AArch64Cpu,
    pages: Vec<u8>,
}

impl Side {
    pub(super) fn new(setup: Setup, jit: bool) -> Self {
        let mut cpu = setup.cpu(&[], jit);
        // EL2 and EL3 use the tables and vectors of EL1.
        let el1 = cpu.sysregs.el1.clone();
        for bank in [&mut cpu.sysregs.el2, &mut cpu.sysregs.el3] {
            bank.sctlr = el1.sctlr;
            bank.ttbr0 = el1.ttbr0;
            // T0SZ and PS
            bank.tcr = 16 | (5 << 16);
            bank.mair = el1.mair;
            bank.vbar = el1.vbar;
        }
        let mut pages = vec![0; (VECTORS - USER_DATA) as usize];
        cpu.memory.read(PHYSICAL + USER_DATA, &mut pages).unwrap();
        Self { cpu, pages }
    }

    /// A CPU with every extension and with access to all of them from EL1.
    pub(super) fn with_every_extension(sctlr: u64, jit: bool) -> Self {
        let setup = Setup {
            features: every_extension(),
            sctlr,
            ..Setup::at(1)
        };
        let mut side = Self::new(setup, jit);
        side.permit_vectors();
        side
    }

    pub(super) fn permit_vectors(&mut self) {
        permit_vectors(&mut self.cpu);
    }

    /// The 16 bytes that the page of `address` has at its offset before a word
    /// runs, or zero outside the data pages.
    pub(super) fn bytes_at(&self, address: u64) -> u128 {
        let offset = address.wrapping_sub(USER_DATA) as usize;
        let bytes = offset
            .checked_add(16)
            .and_then(|end| self.pages.get(offset..end));
        bytes.map_or(0, |bytes| u128::from_le_bytes(bytes.try_into().unwrap()))
    }

    /// Put `word` and an addition at the PC and fill the registers from `seed`.
    /// The addition is native code, so that a region with a word that the
    /// interpreter runs is worth compiling.
    pub(super) fn prepare(&mut self, word: u32, el: u8, seed: u64) {
        let random = &mut Random(seed);
        let cpu = &mut self.cpu;
        cpu.memory.write(PHYSICAL + USER_DATA, &self.pages).unwrap();
        cpu.memory.write_u32(PHYSICAL + CODE, word).unwrap();
        cpu.memory.write_u32(PHYSICAL + CODE + 4, ADD_X0_1).unwrap();
        cpu.clear_jit_cache();
        cpu.clear_exclusive_monitor();
        cpu.current_el = el;
        cpu.sp_sel = el != 0;
        cpu.update_mmu_config();
        cpu.btype = 0;
        // An exception sets it.
        cpu.tco = false;
        cpu.nzcv = random.below(16) as u8;
        for index in 0..31 {
            cpu.set_x(index, general_register(random));
        }
        for index in 0..32 {
            cpu.set_simd(index, vector_register(random));
        }
        for predicate in cpu.sve_p.iter_mut().chain([&mut cpu.sve_ffr]) {
            let bits = random.next();
            *predicate = random.pick(&[0, 0xffff, 0x1111, bits & 0xffff]) as u32;
        }
        // FZ, FZ16, the rounding mode, DN and AHP, and now and then FIZ, AH and NEP.
        let flush = random.pick(&[0, 1 << 19, 1 << 24, 1 << 24 | 1 << 19]);
        let rounding = random.below(4) << 22;
        let special_values = random.below(4) << 25;
        let alternate = if random.below(4) == 0 {
            random.below(8)
        } else {
            0
        };
        // Streaming mode and ZA are on or off.
        let rows = std::array::from_fn(|_| vector_register(random));
        cpu.restore_streaming_state(random.pick(&[0, 1, 2, 3, 3, 3]), rows);
        // An instruction that is illegal in streaming mode seldom faults.
        if cpu.forbids_while_streaming(word) && random.below(8) != 0 {
            cpu.svcr &= 2;
        }
        cpu.fpcr = mask_fpcr((flush | rounding | special_values | alternate) as u32);
        // QC and the condition flags of AArch32.
        cpu.fpsr = random.pick(&[0, 1 << 27, 0x6000_0000, 0xa800_0000u32]);
        cpu.set_current_sp(STACK + 0x800);
        cpu.set_pc(CODE);
    }

    /// [`Self::prepare`] for a CPU with vectors of 256 bits, which is not in
    /// streaming mode.
    pub(super) fn prepare_wide(&mut self, word: u32, el: u8, seed: u64) {
        self.prepare(word, el, seed);
        let cpu = &mut self.cpu;
        cpu.restore_streaming_state(0, [0; 16]);
        let random = &mut Random(!seed);
        for index in 0..32 {
            let halves = [random.next(), random.next()].map(u128::from);
            cpu.set_z_upper(index, halves[0] << 64 | halves[1]);
        }
        for predicate in cpu.sve_p.iter_mut().chain([&mut cpu.sve_ffr]) {
            let bits = random.next() as u32;
            *predicate = random.pick(&[0, u32::MAX, 0x1111_1111, bits]);
        }
    }

    fn state(&self) -> Vec<(String, u128)> {
        let cpu = &self.cpu;
        let mut state = vec![
            ("PC".to_string(), cpu.get_pc().into()),
            ("SP".to_string(), cpu.current_sp().into()),
            ("EL".to_string(), cpu.current_el.into()),
            ("PSTATE".to_string(), cpu.pstate_bits().into()),
            ("ESR".to_string(), cpu.sysregs.el1.esr.into()),
            ("FPCR".to_string(), cpu.fpcr.into()),
            ("FPSR".to_string(), cpu.fpsr.into()),
        ];
        let general = cpu.x.iter().enumerate();
        state.extend(general.map(|(index, &value)| (format!("X{index}"), value.into())));
        let vector = cpu.v.iter().enumerate();
        state.extend(vector.map(|(index, &value)| (format!("V{index}"), value)));
        let predicates = cpu.sve_p.iter().chain([&cpu.sve_ffr]).enumerate();
        state.extend(predicates.map(|(index, &value)| (format!("P{index}"), value.into())));
        let upper = cpu.z_upper.iter().enumerate();
        state.extend(upper.map(|(index, &value)| (format!("Z{index} (upper half)"), value)));
        let rows = cpu.za.iter().enumerate();
        state.extend(rows.map(|(index, &value)| (format!("ZA row {index}"), value)));
        state.push(("SVCR".to_string(), cpu.svcr.into()));
        state
    }

    /// The system registers without the counters, which only the dispatcher
    /// advances.
    fn system_registers(&self) -> SystemRegisters {
        let mut registers = self.cpu.sysregs.clone();
        registers.cntpct_el0 = 0;
        registers.cntvct_el0 = 0;
        registers
    }

    fn memory(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.pages.len()];
        self.cpu
            .memory
            .read(PHYSICAL + USER_DATA, &mut bytes)
            .unwrap();
        bytes
    }

    /// The allocation tags of the data pages, if the memory has some.
    fn allocation_tags(&self) -> Vec<u8> {
        const GRANULE: usize = 16;
        if !self.cpu.memory.has_allocation_tags() {
            return Vec::new();
        }
        let granules = (USER_DATA..VECTORS + 0x1000).step_by(GRANULE);
        granules
            .map(|address| self.cpu.memory.allocation_tag(PHYSICAL + address).unwrap())
            .collect()
    }
}

/// What differs between the two CPUs, or `None` if nothing does.
pub(super) fn difference(native: &Side, direct: &Side) -> Option<String> {
    let mut parts = Vec::new();
    for ((name, native), (_, direct)) in native.state().into_iter().zip(direct.state()) {
        if native != direct {
            parts.push(format!("{name} {native:#x} instead of {direct:#x}"));
        }
    }
    let registers = [native, direct].map(Side::system_registers);
    if registers[0] != registers[1] {
        let [native, direct] = registers.map(|registers| format!("{registers:#x?}"));
        let changed = native
            .lines()
            .zip(direct.lines())
            .filter(|(native, direct)| native != direct)
            .map(|(native, direct)| format!("{} instead of {}", native.trim(), direct.trim()));
        parts.push(format!(
            "system registers {:?}",
            changed.collect::<Vec<_>>()
        ));
    }
    let tags = [native, direct].map(Side::allocation_tags);
    if let Some(granule) = (0..tags[0].len()).find(|&at| tags[0][at] != tags[1][at]) {
        let address = USER_DATA + 16 * granule as u64;
        let [native, direct] = tags.map(|tags| tags[granule]);
        parts.push(format!("tag {native} instead of {direct} at {address:#x}"));
    }
    let (native, direct) = (native.memory(), direct.memory());
    if let Some(offset) = (0..native.len()).find(|&at| native[at] != direct[at]) {
        parts.push(format!("memory at {:#x}", USER_DATA + offset as u64));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

pub(super) fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// Run the region at the PC and deliver the exception that ends it. Returns the
/// number of instructions that were attempted, or 0 without a region.
pub(super) fn run_region(cpu: &mut AArch64Cpu) -> u64 {
    let mode = cpu.jit_mode_tag();
    let Some(region) = cpu.jit_promote_head(mode) else {
        return 0;
    };
    let burst = cpu.jit_run_fast_chain(region, BUDGET, false);
    let fault = match burst.fallback_exit {
        Some(Err(fault)) => fault,
        Some(Ok(CpuExit::Undefined(word))) => ArmError::UndefinedInstruction(word),
        _ => return burst.attempts,
    };
    cpu.deliver_fault(fault).unwrap();
    burst.attempts + 1
}

#[test]
fn native_code_matches_the_interpreter_for_every_encoding() {
    let covered = sweep(Setup::at(1).sctlr, run_region);
    assert!(
        covered >= 1200 || parts_of_names().is_some(),
        "only {covered} encodings ran in regions"
    );
}

#[test]
fn unoptimized_native_code_matches_the_interpreter_for_every_encoding() {
    let covered = without_optimization(|| sweep(Setup::at(1).sctlr, run_region));
    assert!(
        covered >= 1200 || parts_of_names().is_some(),
        "only {covered} encodings ran in regions"
    );
}

/// The CPU of the guest has FIZ, AH and NEP whatever the host has.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_host_without_alternate_handling_matches_the_interpreter_for_every_encoding() {
    use rax_smir::lower::aarch64::without_afp_for_test;

    let covered = without_afp_for_test(|| sweep(Setup::at(1).sctlr, run_region));
    assert!(
        covered >= 1200 || parts_of_names().is_some(),
        "only {covered} encodings ran in regions"
    );
}

/// The atomic instructions of `FEAT_LSE` are loops of exclusive accesses then.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_host_without_atomic_instructions_matches_the_interpreter() {
    use rax_smir::lower::aarch64::without_lse_for_test;

    /// Each encoding has so many times the usual number of words.
    const REPETITIONS: usize = 20;
    let is_modification = |word: u32| word & 0x3f20_0c00 == 0x3820_0000 && word >> 12 & 15 <= 8;
    let is_exclusive_or_swap = |word: u32| word & 0x3f00_0000 == 0x0800_0000;
    let encodings: Vec<_> = (0..REPETITIONS)
        .flat_map(|_| a64_encodings())
        .filter(|encoding| {
            let word = encoding.word(&mut Random(0));
            is_modification(word) || is_exclusive_or_swap(word)
        })
        .collect();
    let count = encodings.len() as u64;
    let run = || sweep_encodings(encodings, Setup::at(1).sctlr, run_region);
    let covered = without_lse_for_test(run);
    assert!(
        covered > count * 9 / 10 || parts_of_names().is_some(),
        "only {covered} of {count} encodings ran in regions"
    );
}

#[test]
fn the_instruction_sized_tier_matches_the_interpreter_for_every_encoding() {
    // This tier compiles no memory access while SP is checked.
    let covered = sweep(SCTLR_M, run_instruction);
    assert!(
        covered >= 400 || parts_of_names().is_some(),
        "only {covered} encodings ran natively"
    );
}

/// [`run_region`] for the native code of one instruction.
pub(super) fn run_instruction(cpu: &mut AArch64Cpu) -> u64 {
    cpu.jit.hot.insert(CODE, A64_JIT_HOT_THRESHOLD - 1);
    let ran = cpu.jit_step_bounded();
    if let Some(fault) = cpu.execution.native_fault.take() {
        cpu.deliver_fault(fault).unwrap();
    }
    u64::from(ran)
}

#[test]
fn an_unaligned_ordered_access_faults_before_its_translation() {
    // DFSC of an alignment fault and of a translation fault at level 3, and WnR.
    const ALIGNMENT: u64 = 0x21;
    const TRANSLATION: u64 = 0x07;
    const WRITE: u64 = 1 << 6;
    // An atomic access reads first.
    let accesses = [
        (0xc8df_fc22, 8, 0, "ldar x2, [x1]"),
        (0x48df_fc22, 2, 0, "ldarh w2, [x1]"),
        (0x889f_fc22, 4, WRITE, "stlr w2, [x1]"),
        (0xf8bf_c022, 8, 0, "ldapr x2, [x1]"),
        (0xc8e4_fc22, 8, 0, "casal x4, x2, [x1]"),
        (0x0824_7c22, 8, 0, "casp w4, w5, w2, w3, [x1]"),
        (0x4824_7c22, 16, 0, "casp x4, x5, x2, x3, [x1]"),
        (0xf8e4_0022, 8, 0, "ldaddal x4, x2, [x1]"),
        (0x7824_8022, 2, 0, "swph w4, w2, [x1]"),
    ];
    let setup = Setup {
        features: AArch64Config::v9_0().features,
        sctlr: SCTLR_M | SCTLR_A,
        ..Setup::at(1)
    };
    let tiers: [(&str, fn(&mut AArch64Cpu) -> u64); 2] =
        [("region", run_region), ("instruction", run_instruction)];
    for (tier, run_native) in tiers {
        let mut sides = [true, false].map(|jit| Side::new(setup, jit));
        for (word, bytes, write, name) in accesses {
            for (el, page) in [
                (0, USER_DATA),
                (0, UNMAPPED),
                (1, KERNEL_DATA),
                (1, UNMAPPED),
            ] {
                for misalignment in [0, 1, bytes / 2, bytes - 1] {
                    let address = page + 0x40 + misalignment;
                    let context = format!("{tier}, {name} at {address:#x}, EL{el}");
                    for side in &mut sides {
                        side.prepare(word, el, address);
                        side.cpu.set_x(1, address);
                    }
                    let [native, direct] = &mut sides;
                    for _ in 0..run_native(&mut native.cpu) {
                        direct.cpu.step_system().unwrap();
                    }
                    assert_eq!(difference(native, direct), None, "{context}");
                    // Neither tier has to run the instruction.
                    if direct.cpu.get_pc() == CODE {
                        for side in &mut sides {
                            side.cpu.step_system().unwrap();
                        }
                    }
                    let direct = &sides[1].cpu;
                    let syndrome = direct.sysregs.el1.esr;
                    let is_mapped = page != UNMAPPED;
                    if misalignment != 0 {
                        assert!(took_exception(direct), "{context}: no fault");
                        let reported = syndrome & (WRITE | 0x3f);
                        assert_eq!(reported, ALIGNMENT | write, "{context}: ESR");
                    } else if took_exception(direct) {
                        assert_eq!(syndrome & 0x3f, TRANSLATION, "{context}: ESR");
                        assert!(!is_mapped, "{context}: fault");
                    } else {
                        assert!(is_mapped, "{context}: no fault");
                    }
                }
            }
        }
    }
}

/// A sweep is limited to the encodings that have one of these parts, separated
/// by commas, in their names.
fn parts_of_names() -> Option<String> {
    std::env::var("RAX_A64_JIT_SWEEP_NAMES").ok()
}

/// Compare `run_native`, which returns the number of instructions that it
/// attempted, with the interpreter. Returns how many encodings ran natively.
fn sweep(sctlr: u64, run_native: impl Fn(&mut AArch64Cpu) -> u64) -> u64 {
    sweep_encodings(a64_encodings(), sctlr, run_native)
}

/// [`sweep`] over some of the encodings.
fn sweep_encodings(
    mut encodings: Vec<Encoding>,
    sctlr: u64,
    run_native: impl Fn(&mut AArch64Cpu) -> u64,
) -> u64 {
    if let Some(parts) = parts_of_names() {
        let has_one = |name: &str| parts.split(',').any(|part| name.contains(part));
        encodings.retain(|encoding| has_one(&encoding.name));
    }
    let words = setting("RAX_A64_JIT_SWEEP_WORDS", WORDS_PER_ENCODING);
    let seed = setting("RAX_A64_JIT_SWEEP_SEED", 0);

    let configs = [
        AArch64Config::v8_0(),
        AArch64Config::v8_2(),
        AArch64Config::v9_0(),
    ]
    .map(|config| config.features);
    let both_sides = |config: usize| {
        [true, false].map(|jit| match configs.get(config) {
            Some(&features) => {
                let setup = Setup {
                    features,
                    sctlr,
                    ..Setup::at(1)
                };
                Side::new(setup, jit)
            }
            None if config == configs.len() => Side::with_every_extension(sctlr, jit),
            None => Side::with_every_extension(sctlr | SCTLR_A, jit),
        })
    };
    let mut sides: Vec<_> = (0..configs.len() + 2).map(both_sides).collect();

    let mut random = Random(seed);
    let mut compared = 0;
    let mut covered = 0;
    let mut failures = BTreeMap::<&str, (u64, String)>::new();
    for encoding in &encodings {
        let mut ran = false;
        for index in 0..words {
            let word = sweep_word(encoding, &mut random);
            let state_seed = random.next();
            let el = random.pick(&[0, 0, 1, 1, 2, 3]) as u8;
            // A misaligned SP faults where it is checked.
            let sp = STACK + 0x800 + random.pick(&[0, 0, 0, 8]);
            let config = index as usize % sides.len();
            let [native, direct] = &mut sides[config];
            native.prepare(word, el, state_seed);
            native.cpu.set_current_sp(sp);
            let attempts = run_native(&mut native.cpu);
            direct.prepare(word, el, state_seed);
            direct.cpu.set_current_sp(sp);
            for _ in 0..attempts {
                direct.cpu.step_system().unwrap();
            }
            compared += u64::from(attempts != 0);
            ran |= attempts != 0;
            let difference = difference(native, direct);
            // A write to a system register can keep all later words from
            // running.
            let is_system = word >> 22 == 0xd500_0000 >> 22;
            let renew = is_system || difference.is_some();
            if let Some(difference) = difference {
                let failure = failures.entry(&encoding.name).or_insert_with(|| {
                    direct.prepare(word, el, state_seed);
                    let [n, m] = [5, 16].map(|field| direct.cpu.v[(word >> field) as usize & 31]);
                    let first = format!(
                        "{word:#010x} at EL{el}, configuration {config}, SP {sp:#x}, \
                         {attempts} instructions, FPCR {:#x}, Vn {n:#x}, Vm {m:#x}: {difference}",
                        direct.cpu.fpcr
                    );
                    (0, first)
                });
                failure.0 += 1;
            }
            if renew {
                sides[config] = both_sides(config);
            }
        }
        covered += u64::from(ran);
    }
    println!("{compared} words of {covered} encodings ran in native code");
    let report: Vec<_> = failures
        .iter()
        .map(|(name, (count, first))| format!("{name}: {count} words, first {first}"))
        .collect();
    assert!(report.is_empty(), "{}", report.join("\n"));
    covered
}
