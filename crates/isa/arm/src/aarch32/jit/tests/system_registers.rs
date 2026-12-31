//! Tests of the native forms of system register transfers. Every encoding of
//! CP15 and of the floating-point system registers runs on every core, in the
//! interpreter and as the operation that native code executes.

use std::collections::BTreeSet;

use super::differential::{Random, check};
use super::env::TestEnv;
use super::sync::looping;
use crate::aarch32::cpu::{Armv7Cpu, ProcessorMode};
use crate::aarch32::execute::instructions::ExclusiveMonitor;
use crate::aarch32::jit::config::{NoMemory, admits, region_config};
use crate::aarch32::jit::discover::region_instruction;
use crate::aarch32::jit::rehearsal::RehearsedState;
use crate::aarch32::jit::system::{self, Outcome};
use crate::aarch32::memory::tlb::EndedTranslations;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::common::sysreg::Cp15Encoding;
use rax_model_arm::decoder::{DecodedInsn, Decoder};
use rax_smir::abi::aarch32::links::A32Change;
use rax_smir::lower::cross::arm::aarch32::region::op::{ItState, Op, SystemValue};

const PC: u32 = 0x8000;
/// The register of the transfers.
const RT: usize = 5;
const READ: u32 = 1 << 20;

const EVERY_ISA: [Aarch32Isa; 15] = [
    Aarch32Isa::V4,
    Aarch32Isa::V4T,
    Aarch32Isa::V5T,
    Aarch32Isa::V5TE,
    Aarch32Isa::V5TEJ,
    Aarch32Isa::Xscale,
    Aarch32Isa::Iwmmxt,
    Aarch32Isa::Iwmmxt2,
    Aarch32Isa::V6,
    Aarch32Isa::V6T2,
    Aarch32Isa::V6K,
    Aarch32Isa::V7A,
    Aarch32Isa::V7AVirt,
    Aarch32Isa::V7ALpae,
    Aarch32Isa::V8A32,
];

/// MCR and MRC of CP15 with [`RT`].
fn cp15_transfers() -> impl Iterator<Item = u32> {
    (0..1 << 14).flat_map(|fields: u32| {
        let [crn, op1, crm, op2] =
            [(10, 15), (7, 7), (3, 15), (0, 7)].map(|(shift, mask)| fields >> shift & mask);
        let write = 0xee00_0f10 | op1 << 21 | crn << 16 | (RT as u32) << 12 | op2 << 5 | crm;
        [write, write | READ]
    })
}

/// MCR and MRC of the coprocessors other than CP15 with [`RT`] and with the PC.
fn other_transfers() -> impl Iterator<Item = u32> {
    (0..15).flat_map(|coprocessor: u32| {
        [0, 1 << 21, 7 << 21, 3 << 16, 5, 7 << 5]
            .into_iter()
            .flat_map(move |fields| {
                let write = 0xee00_0010 | coprocessor << 8 | fields;
                let of_rt = write | (RT as u32) << 12;
                [of_rt, of_rt | READ, write | 0xf000, write | READ | 0xf000]
            })
    })
}

/// VMSR and VMRS of all registers with [`RT`].
fn fp_transfers() -> impl Iterator<Item = u32> {
    (0..16).flat_map(|register: u32| {
        let write = 0xeee0_0a10 | register << 16 | (RT as u32) << 12;
        [write, write | READ]
    })
}

/// The registers that [`Cp15State::read`](crate::aarch32::system::cp15::Cp15State::read)
/// knows.
fn known_registers(cpu: &Armv7Cpu) -> Vec<Cp15Encoding> {
    cp15_transfers()
        .filter(|word| word & READ != 0)
        .map(encoding_of)
        .filter(|&register| cpu.cp15.read(register).is_some())
        .collect()
}

fn encoding_of(word: u32) -> Cp15Encoding {
    let field = |lsb: u32, mask: u32| (word >> lsb & mask) as u8;
    Cp15Encoding::new(field(16, 15), field(21, 7), field(0, 15), field(5, 7))
}

/// A CPU in Supervisor mode with different values in its system registers.
fn privileged(profile: Aarch32CoreProfile, random: &mut Random) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    env.takes_exceptions = true;
    env.set_mode(ProcessorMode::Supervisor);
    let cpu = &mut env.cpu;
    let cp15 = &mut cpu.cp15;
    for register in [&mut cp15.ctr, &mut cp15.tcmtr, &mut cp15.tlbtr] {
        *register = random.word();
    }
    for register in [&mut cp15.mpidr, &mut cp15.id_dfr0, &mut cp15.id_afr0] {
        *register = random.word();
    }
    cp15.id_mmfr = std::array::from_fn(|_| random.word());
    for register in &mut cp15.id_isar[..5] {
        *register = random.word();
    }
    for register in [&mut cp15.dacr, &mut cp15.actlr, &mut cp15.contextidr] {
        *register = random.word();
    }
    for register in [&mut cp15.dfsr, &mut cp15.ifsr, &mut cp15.adfsr] {
        *register = random.word();
    }
    for register in [&mut cp15.aifsr, &mut cp15.dfar, &mut cp15.ifar] {
        *register = random.word();
    }
    for register in [&mut cp15.pmcr, &mut cp15.pmcntenset, &mut cp15.pmccntr] {
        *register = random.word();
    }
    for register in [&mut cp15.pmuserenr, &mut cp15.cntfrq, &mut cp15.cntkctl] {
        *register = random.word();
    }
    cp15.ttbr0 = random.next();
    cp15.ttbr1 = random.next();
    cp15.ttbcr = random.word() >> 1;
    cp15.fcseidr = random.word();
    cpu.xscale.aux_cr = random.below(4);
    cpu.xscale.cpar = 3;
    cpu.tcm.dcache_lockdown = random.word();
    cpu.tcm.icache_lockdown = random.word();
    env
}

/// The core profiles in all states that decide which transfers they have.
fn cpus(random: &mut Random) -> Vec<(String, TestEnv)> {
    let mut cpus: Vec<(String, TestEnv)> = EVERY_ISA
        .iter()
        .map(|&isa| {
            let profile = Aarch32CoreProfile::for_isa(isa);
            (format!("{isa:?}"), privileged(profile, random))
        })
        .collect();
    let vfp9 = Aarch32CoreProfile::arm926ejs(true);
    cpus.push(("ARM926 with a VFP9-S".into(), privileged(vfp9, random)));
    for isa in [Aarch32Isa::V6K, Aarch32Isa::V7AVirt, Aarch32Isa::V8A32] {
        let profile = Aarch32CoreProfile::for_isa(isa);
        let mut env = privileged(profile, random);
        env.cpu.cp15.scr = 1;
        env.cpu.set_nonsecure(true);
        cpus.push((format!("{isa:?} in Non-secure state"), env.clone()));
        // Hyp mode traps the identification registers and those with CRn 5.
        env.cpu.cp15.hcr = 0xf << 15;
        cpus.push((format!("{isa:?} with HCR.TID"), env.clone()));
        env.cpu.cp15.hcr = 0;
        env.cpu.standalone_hstr = Some(1 << 5);
        cpus.push((format!("{isa:?} with HSTR.T5"), env));
        let mut env = privileged(profile, random);
        env.cpu.vfp.fpexc = 0;
        cpus.push((format!("{isa:?} without FPEXC.EN"), env.clone()));
        env.cpu.cp15.cpacr = crate::aarch32::system::cp15::Cpacr::from_bits(0);
        cpus.push((format!("{isa:?} without CPACR.cp10"), env));
        let mut env = privileged(profile, random);
        env.set_mode(ProcessorMode::User);
        cpus.push((format!("{isa:?} in User mode"), env));
    }
    cpus
}

/// The aligned word at `offset` in the CPU.
fn word_at(cpu: &mut Armv7Cpu, offset: u32) -> &mut u32 {
    let offset = offset as usize;
    assert!(offset.is_multiple_of(4) && offset + 4 <= size_of::<Armv7Cpu>());
    // SAFETY: the word is inside the CPU, whose alignment is at least 4, and all
    // the fields with system registers are integers. The result borrows the CPU.
    unsafe { &mut *(&raw mut *cpu).cast::<u8>().add(offset).cast::<u32>() }
}

/// Does what native code does for `op`, which writes no more than one register.
fn apply(op: &Op, cpu: &mut Armv7Cpu) {
    let written = cpu.regs[RT];
    match *op {
        Op::Nop => {}
        Op::ReadSystemRegister { rd, source } => {
            assert_eq!(rd, Some(RT as u8));
            cpu.regs[RT] = match source {
                SystemValue::Constant(value) => value,
                SystemValue::Register { offset, mask, ones } => *word_at(cpu, offset) & mask | ones,
            };
        }
        Op::WriteSystemRegister { offset, mask, .. } => *word_at(cpu, offset) = written & mask,
        Op::SelectTranslation {
            change,
            offset,
            mask,
            next,
            ..
        } => {
            assert_eq!(next, u64::from(PC + 4));
            *word_at(cpu, offset) = written & mask;
            if change == A32Change::TranslationTable {
                *word_at(cpu, offset + 4) = 0;
            }
        }
        Op::KeepSystemRegister {
            offset,
            mask,
            ones,
            kept,
            ..
        } => {
            let register = word_at(cpu, offset);
            *register = written & mask | ones | *register & kept;
        }
        ref op => panic!("{op:?} is no transfer of a system register"),
    }
}

/// Everything that a transfer can change.
fn observe(cpu: &Armv7Cpu, known: &[Cp15Encoding]) -> (RehearsedState, Vec<Option<u32>>) {
    let cp15 = &cpu.cp15;
    let mut registers: Vec<Option<u32>> = known.iter().map(|&known| cp15.read(known)).collect();
    let others = [
        cp15.cntp_tval,
        cp15.cntp_ctl,
        cp15.cntv_tval,
        cp15.cntv_ctl,
        cpu.tcm.dcache_lockdown,
        cpu.tcm.icache_lockdown,
        cpu.tlb_lockdown,
        u32::from(cpu.is_halted),
    ];
    registers.extend(others.map(Some));
    registers.push(cpu.standalone_hstr);
    (RehearsedState::new(cpu, Vec::new()), registers)
}

fn decode(word: u32, isa: Aarch32Isa) -> Option<DecodedInsn> {
    Decoder::new_arm()
        .decode_for_isa(&word.to_le_bytes(), isa)
        .ok()
}

/// Native code has the effect of the interpreter for each transfer that it
/// executes. The transfers that the runtime executes are listed.
#[test]
fn every_transfer_matches_the_interpreter() {
    const SEED: u64 = 0xc15_0001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for (name, mut env) in cpus(&mut random) {
        let isa = env.cpu.core_profile().isa;
        let config = region_config(&mut env);
        let known = known_registers(&env.cpu);
        let mut native = 0;
        let mut by_runtime = BTreeSet::new();
        let transfers = cp15_transfers().chain(fp_transfers());
        for word in transfers.chain(other_transfers()) {
            let Some(insn) = decode(word, isa) else {
                continue;
            };
            if !admits(&mut env.cpu, &insn, 0) {
                continue;
            }
            for value in [random.word(), 0, u32::MAX] {
                let mut expected = env.cpu.clone();
                expected.regs[RT] = value;
                expected.regs[15] = PC;
                let mut actual = expected.clone();
                let mut monitor = ExclusiveMonitor::new();
                let outcome = system::execute(&mut expected, &mut NoMemory, &mut monitor, &insn);
                let op = region_instruction(&insn, PC, ItState::default(), &config).op;
                let is_transfer = matches!(
                    op,
                    Op::ReadSystemRegister { .. }
                        | Op::WriteSystemRegister { .. }
                        | Op::SelectTranslation { .. }
                        | Op::KeepSystemRegister { .. }
                        | Op::Nop
                );
                if !is_transfer {
                    if matches!(op, Op::System(_)) && outcome == Outcome::Complete {
                        by_runtime.insert(word);
                    }
                    continue;
                }
                native += 1;
                assert_eq!(outcome, Outcome::Complete, "{word:#x} on {name}: {op:?}");
                apply(&op, &mut actual);
                actual.regs[15] = expected.regs[15];
                let ended = expected.ended_translations;
                assert!(
                    observe(&actual, &known) == observe(&expected, &known)
                        && ended == env.cpu.ended_translations,
                    "{word:#x} with {value:#x} on {name}: {op:?}"
                );
            }
        }
        println!(
            "{name}: {native} native, {} by the runtime",
            by_runtime.len()
        );
        let has_traps = name.contains("HCR") || name.contains("HSTR");
        if !has_traps && env.cpu.is_privileged() {
            assert_eq!(
                transfers_of_runtime(&by_runtime, isa),
                expected_of_runtime(&name)
            );
        }
    }
}

/// The names of the transfers in `words`, except those that end translations.
fn transfers_of_runtime(words: &BTreeSet<u32>, isa: Aarch32Isa) -> Vec<String> {
    let is_pre_v6 = Aarch32CoreProfile::for_isa(isa).is_pre_v6();
    let of_cp15 = words.iter().filter(|&word| word >> 8 & 15 == 15);
    let names = of_cp15.filter_map(|&word| {
        let is_read = word & READ != 0;
        let register = encoding_of(word);
        let ended = EndedTranslations::of(register, 0, is_pre_v6);
        let ends_translations = !is_read && ended != EndedTranslations::None;
        (!ends_translations).then(|| {
            let name = if is_read { "MRC" } else { "MCR" };
            let Cp15Encoding { crn, op1, crm, op2 } = register;
            format!("{name} c{crn}, {op1}, c{crm}, {op2}")
        })
    });
    names.collect()
}

/// What only the runtime transfers on the CPU `name`.
fn expected_of_runtime(name: &str) -> Vec<&'static str> {
    let is_arm926 = name.starts_with("V5TEJ") || name.starts_with("ARM926");
    let is_xscale = name.starts_with("Xscale") || name.starts_with("Iwmmxt");
    if is_xscale {
        return vec![
            "MCR c1, 0, c0, 0",
            "MCR c13, 0, c0, 0",
            "MCR c15, 0, c1, 0", // access to coprocessors 0 and 1
        ];
    }
    if is_arm926 {
        // SCTLR, the FCSE and the regions of the TCMs.
        return vec![
            "MCR c1, 0, c0, 0",
            "MCR c13, 0, c0, 0",
            "MRC c9, 0, c1, 0",
            "MRC c9, 0, c1, 1",
        ];
    }
    if name.starts_with("V4") || name.starts_with("V5") {
        return vec!["MCR c1, 0, c0, 0", "MCR c13, 0, c0, 0"];
    }
    let mut expected = vec![
        "MCR c1, 0, c0, 0",  // SCTLR
        "MCR c1, 0, c0, 2",  // CPACR
        "MCR c2, 0, c0, 1",  // TTBR1
        "MCR c2, 0, c0, 2",  // TTBCR
        "MCR c9, 0, c12, 1", // PMCNTENSET
        "MCR c9, 0, c12, 2", // PMCNTENCLR
        "MCR c13, 0, c0, 0", // FCSEIDR
        "MRC c0, 0, c2, 5",  // ID_ISAR5
        "MRC c0, 0, c2, 7",  // ID_ISAR6
    ];
    if !name.contains("Non-secure") {
        // SCR and SDER.
        expected.extend(["MRC c1, 0, c1, 0", "MRC c1, 0, c1, 1"]);
    }
    // CPACR and NSACR.
    expected.extend(["MRC c1, 0, c0, 2", "MRC c1, 0, c1, 2"]);
    expected
}

/// The emitted code of each transfer that has a register of its own.
#[test]
fn every_register_is_transferred_by_native_code() {
    const SEED: u64 = 0xc15_0002;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut registers = 0;
    for (name, mut env) in cpus(&mut random) {
        let profile = env.cpu.core_profile();
        let config = region_config(&mut env);
        for word in cp15_transfers().chain(fp_transfers()) {
            let Some(insn) = decode(word, profile.isa) else {
                continue;
            };
            if !admits(&mut env.cpu, &insn, 0) {
                continue;
            }
            let op = region_instruction(&insn, PC, ItState::default(), &config).op;
            let is_tested = match op {
                Op::ReadSystemRegister { source, .. } => {
                    source != SystemValue::Constant(0) || random.one_in(500)
                }
                Op::WriteSystemRegister { .. }
                | Op::SelectTranslation { .. }
                | Op::KeepSystemRegister { .. } => true,
                _ => false,
            };
            if !is_tested {
                continue;
            }
            registers += 1;
            let rt = random.pick(&[0, 5, 11, 14]);
            let condition = random.pick(&[0xe, 0xe, 0, 1]);
            let word = word & 0x0fff_0fff | condition << 28 | rt << 12;
            let body = [
                word,
                0xe084_4000 | rt,       // add r4, r4, rt
                0xe020_0004 | rt << 12, // eor rt, r0, r4
            ];
            let looped = looping(profile, &body);
            let mut trial = env.clone();
            trial.memory = looped.memory;
            let pc = looped.cpu.regs[15];
            trial.cpu.regs = looped.cpu.regs;
            trial.cpu.regs[15] = pc;
            trial.cpu.cpsr.z = random.one_in(2);
            let label = || format!("{word:#x} on {name}: {op:?}");
            for budget in [1, 2, 3, 5, 60] {
                let stats = check(&trial, budget, &label);
                assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
            }
            // With the condition flags as the destination, and in Thumb code.
            if matches!(op, Op::ReadSystemRegister { .. }) && word >> 8 & 15 == 15 {
                let flags = [word | 0xf000, 0x1284_4001, 0xb284_4002];
                trial.load_words(pc, &flags);
                check(&trial, 3, &label);
            }
            if profile.has_thumb2() {
                let halves = [(word >> 16) as u16 & 0xfff | 0xe000, word as u16];
                trial.load_halfwords(pc, &[halves[0], halves[1], 0x4404, 0xe7fb]);
                trial.cpu.cpsr.t = true;
                check(&trial, 30, &label);
            }
        }
    }
    println!("{registers} transfers");
    assert!(registers > 1000);
}
