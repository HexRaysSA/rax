//! Tests of status and system register transfers.

use super::differential::{Random, check, randomize};
use super::env::{CODE, TestEnv};
use super::sync::looping;
use crate::aarch32::cpu::{ProcessorMode, Psr};
use crate::aarch32::jit::{RegionJit, RegionStats};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::decoder::Decoder;

const IRQ: u32 = 1 << 7;
const FIQ: u32 = 1 << 6;

fn v7() -> Aarch32CoreProfile {
    Aarch32CoreProfile::for_isa(Aarch32Isa::V7A)
}

fn profiles() -> [Aarch32CoreProfile; 5] {
    [
        Aarch32CoreProfile::cortex_a32_v8a32(),
        v7(),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V6K),
        Aarch32CoreProfile::arm926ejs(true),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V4T),
    ]
}

/// A Supervisor mode CPU that runs `halfwords` 100 times with Thumb code.
fn looping_thumb(halfwords: &[u16]) -> TestEnv {
    let mut env = TestEnv::with_profile(v7());
    randomize(&mut env, &mut Random::new(0x7b));
    env.set_mode(ProcessorMode::Supervisor);
    env.cpu.cpsr.t = true;
    env.cpu.regs[6] = 100;
    let mut code = halfwords.to_vec();
    code.push(0x3e01); // subs r6, #1
    let distance = code.len() as u16 + 2;
    code.push(0xd100 | distance.wrapping_neg() & 0xff); // bne
    code.push(0xe7fe); // b .
    env.load_halfwords(CODE, &code);
    env
}

/// Runs code that is all native on every host that has native code.
fn check_native(env: &TestEnv, budget: u32, label: &dyn Fn() -> String) -> RegionStats {
    let stats = check(env, budget, label);
    if RegionJit::supported() {
        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
        assert!(
            stats.native_instructions > u64::from(budget) * 9 / 10,
            "{}: {stats:?}",
            label()
        );
    }
    stats
}

#[test]
fn fpscr_writes_run_natively_unless_they_change_a_mode() {
    let body = [
        0xeef1_0a10, // vmrs r0, fpscr
        0xe020_1005, // eor r1, r0, r5
        0xeee1_1a10, // vmsr fpscr, r1
        0xee80_0a81, // vdiv.f32 s0, s1, s2
        0xeef1_2a10, // vmrs r2, fpscr
        0xe086_6002, // add r6, r6, r2
        0xeee1_0a10, // vmsr fpscr, r0
        0xeef1_2a10, // vmrs r2, fpscr
        0xe026_6362, // eor r6, r6, r2, ror #6
    ];
    let profiles = [
        Aarch32CoreProfile::cortex_a32_v8a32(),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V7A),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V6K),
        Aarch32CoreProfile::arm926ejs(true),
    ];
    // Results, reserved bits and then each mode.
    let results = [0, 1, 0x9f, 0x0800_0000, 0xf000_0000, 0xf800_00ff];
    let modes = [
        0x0008_0000,
        0x0001_0000,
        0x0010_0000,
        0x0040_0000,
        0x00c0_0000,
        0x0100_0000,
        0x0200_0000,
        0x0400_0000,
        0x0000_0100,
        0xffff_ffff,
    ];
    for profile in profiles {
        for flipped in results.into_iter().chain(modes) {
            let mut env = looping(profile, &body);
            // One divided by three is inexact.
            env.cpu.vfp.dregs[0] = 0x3f80_0000 << 32;
            env.cpu.vfp.dregs[1] = 0x4040_0000;
            env.cpu.vfp.write_fpscr(0x5000_0011);
            env.cpu.regs[5] = flipped;
            env.cpu.regs[6] = 0;
            let label = || format!("{:?}, FPSCR bits {flipped:#010x}", profile.isa);
            if results.contains(&flipped) {
                check_native(&env, 1000, &label);
            } else {
                check(&env, 1000, &label);
            }
            for budget in 1..24 {
                check(&env, budget, &label);
            }
        }
    }
}

/// Native code goes from A32 to T32 code and back without the runtime. MRS
/// reads the bit for the instruction set as zero in both, and those of an IT
/// block.
#[test]
fn status_reads_do_not_tell_the_instruction_set() {
    let a32 = [
        0xe10f_0000, // main: mrs r0, cpsr
        0xe084_41e0, // add r4, r4, r0, ror #3
        0xfa00_0004, // blx function
        0xe10f_1000, // mrs r1, cpsr
        0xe025_5261, // eor r5, r5, r1, ror #4
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fff8, // bne main
        0xeaff_fffe, // b .
    ];
    let function = [
        0xf3ef, 0x8200, // mrs r2, cpsr
        0x18ad, // adds r5, r5, r2
        0xbf08, // it eq
        0xf3ef, 0x8300, // mrseq r3, cpsr
        0x18ed, // adds r5, r5, r3
        0x4770, // bx lr
    ];
    for profile in &profiles()[..2] {
        for starts_in_function in [false, true] {
            let mut env = TestEnv::with_profile(*profile);
            randomize(&mut env, &mut Random::new(0x5c));
            env.set_mode(ProcessorMode::Supervisor);
            env.load_words(CODE, &a32);
            env.load_halfwords(CODE + 0x20, &function);
            env.cpu.regs[6] = 100;
            env.cpu.regs[14] = CODE;
            env.cpu.cpsr.t = starts_in_function;
            env.cpu.regs[15] = CODE + if starts_in_function { 0x20 } else { 0 };
            let label = || format!("{:?}, in the function: {starts_in_function}", profile.isa);
            for budget in 1..20 {
                check(&env, budget, &label);
            }
            check_native(&env, 1000, &label);
        }
    }
}

/// A critical section as kernels write it: before CPS existed, and with it.
const MASKED_BY_MSR: [u32; 6] = [
    0xe10f_0000, // mrs r0, cpsr
    0xe380_1080, // orr r1, r0, #0x80
    0xe121_f001, // msr cpsr_c, r1
    0xe024_4204, // eor r4, r4, r4, lsl #4
    0xe121_f000, // msr cpsr_c, r0
    0xe084_4000, // add r4, r4, r0
];
const MASKED_BY_CPS: [u32; 6] = [
    0xe10f_0000, // mrs r0, cpsr
    0xf10c_00c0, // cpsid if
    0xe024_4204, // eor r4, r4, r4, lsl #4
    0xf108_01c0, // cpsie aif
    0xe129_f000, // msr cpsr_fc, r0
    0xe084_4000, // add r4, r4, r0
];

#[test]
fn critical_sections_run_natively() {
    let modes = [ProcessorMode::Supervisor, ProcessorMode::System];
    for profile in profiles() {
        for mode in modes {
            let has_cps = !profile.is_pre_v6();
            for body in [Some(&MASKED_BY_MSR), has_cps.then_some(&MASKED_BY_CPS)] {
                let Some(body) = body else { continue };
                let mut env = looping(profile, body);
                env.set_mode(mode);
                let label = || format!("{:?} in {mode:?} mode: {body:#010x?}", profile.isa);
                // MSR of the flags writes Q, which ARMv4 lacks.
                check_native(&env, 700, &label);
                for budget in 1..20 {
                    check(&env, budget, &label);
                }
            }
        }
    }
    let body = [
        0xf3ef, 0x8000, // mrs r0, cpsr
        0xb672, // cpsid i
        0xea84, 0x04f0, // eor.w r4, r4, r0, ror #3
        0xb662, // cpsie i
        0xf3ef, 0x8200, // mrs r2, cpsr
        0xb673, // cpsid if
        0x1914, // adds r4, r2, r4
        0xf380, 0x8100, // msr cpsr_c, r0
    ];
    let env = looping_thumb(&body);
    check_native(&env, 900, &|| "Thumb".to_string());
    for budget in 1..30 {
        check(&env, budget, &|| "Thumb".to_string());
    }
}

/// The handler of each exception reads the masks that AArch32.EnterMode sets for
/// its mode, and a return restores those of the program.
#[test]
fn handlers_read_the_masks_of_their_mode() {
    const ABORT: u32 = 1 << 8;
    // The instruction, its vector, the return and the masks.
    let exceptions = [
        ("SVC", 0xef00_0000, 0x08, 0xe1b0_f00e, IRQ),
        ("UDF", 0xe7f0_00f0, 0x04, 0xe1b0_f00e, IRQ),
        ("BKPT", 0xe120_0070, 0x0c, 0xe1b0_f00e, ABORT | IRQ),
        // ldr r0, [r8] without memory; subs pc, lr, #4
        ("data abort", 0xe598_0000, 0x10, 0xe25e_f004, ABORT | IRQ),
    ];
    for profile in profiles() {
        for (name, word, vector, end, masks) in exceptions {
            if name == "BKPT" && profile.isa == Aarch32Isa::V4T {
                continue;
            }
            for mode in [ProcessorMode::User, ProcessorMode::System] {
                for before in [0, FIQ, ABORT] {
                    let mut env = TestEnv::with_profile(profile);
                    env.move_ram(0);
                    env.takes_exceptions = true;
                    env.cpu.cp15.sctlr.set_v(false);
                    env.set_mode(mode);
                    let implemented = profile.psr_implemented_mask();
                    let before = before & implemented;
                    env.cpu.cpsr = Psr::from_u32(mode as u32 | before);
                    env.cpu.regs[6] = 100;
                    env.cpu.regs[8] = 0x5000_0000;
                    env.cpu.regs[15] = 0x100;
                    // b 0x200
                    env.load_words(vector, &[0xea00_0000 | (0x200 - vector - 8) / 4]);
                    env.load_words(
                        0x100,
                        &[
                            word,
                            0xe10f_5000, // mrs r5, cpsr
                            0xe256_6001, // subs r6, r6, #1
                            0x1aff_fffb, // bne 0x100
                            0xeaff_fffe, // b .
                        ],
                    );
                    // mrs r7, cpsr
                    env.load_words(0x200, &[0xe10f_7000, end]);
                    let label = || format!("{name} in {mode:?} on {:?}, {before:#x}", profile.isa);
                    let stats = check(&env, 7 * 90, &label);
                    if RegionJit::supported() {
                        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
                    }
                    let mut jit = RegionJit::new();
                    jit.set_threshold(1);
                    env.run(&mut jit, 7 * 90);
                    let expected = before | masks & implemented;
                    assert_eq!(env.cpu.regs[7] & 0x1c0, expected, "{}", label());
                    let is_readable = mode != ProcessorMode::User;
                    if is_readable {
                        assert_eq!(env.cpu.regs[5] & 0x1c0, before, "{}", label());
                    }
                }
            }
        }
    }
}

#[test]
fn a_pending_interrupt_ends_the_run_where_it_is_unmasked() {
    let v6 = Aarch32CoreProfile::for_isa(Aarch32Isa::V6K);
    for body in [MASKED_BY_MSR, MASKED_BY_CPS] {
        for masked in [0, IRQ, FIQ, IRQ | FIQ] {
            for pending in [IRQ, FIQ, IRQ | FIQ] {
                if pending & !masked != 0 {
                    continue;
                }
                let mut env = looping(v6, &body);
                env.set_mode(ProcessorMode::Supervisor);
                env.cpu.cpsr.i = masked & IRQ != 0;
                env.cpu.cpsr.f = masked & FIQ != 0;
                env.interrupts = pending;
                let label = || format!("masked {masked:#x}, pending {pending:#x}: {body:#010x?}");
                check(&env, 700, &label);
            }
        }
    }
    // Every other interrupt can be unmasked natively.
    let body = [
        0xf108_0080, // cpsie i
        0xe024_4204, // eor r4, r4, r4, lsl #4
        0xf10c_0080, // cpsid i
    ];
    let mut env = looping(v6, &body);
    env.set_mode(ProcessorMode::Supervisor);
    env.cpu.cpsr.f = true;
    env.interrupts = FIQ;
    check_native(&env, 400, &|| "a masked fast interrupt".to_string());
}

/// The wait of a spinlock ends at once if another CPU has sent an event.
#[test]
fn a_wait_for_an_event_that_is_there_stays_native() {
    let with_event = [
        0xe320_f004, // sev
        0xe320_f002, // wfe
    ];
    let env = looping(v7(), &with_event);
    let stats = check(&env, 400, &|| "sev, wfe".to_string());
    assert_eq!(stats.callouts, 0, "{stats:?}");
    assert!(stats.system > 190, "{stats:?}");

    // Only the first WFE finds an event.
    let mut env = looping(v7(), &with_event[1..]);
    env.cpu.send_event(true);
    for budget in 1..12 {
        check(&env, budget, &|| "wfe".to_string());
    }

    // The hints do nothing before ARMv6.
    let hints = [0xe320_f002, 0xe320_f003, 0xe320_f004, 0xe320_f005];
    for isa in [Aarch32Isa::V4T, Aarch32Isa::V5TE] {
        let env = looping(Aarch32CoreProfile::for_isa(isa), &hints);
        let stats = check_native(&env, 600, &|| format!("{isa:?}"));
        assert_eq!(stats.system, 0, "{stats:?}");
    }
}

#[test]
fn a_change_of_mode_or_endianness_leaves_the_region() {
    let to_irq_and_back = [
        0xf10e_0092, // cpsid i, #18
        0xe14f_0000, // mrs r0, spsr
        0xe28d_d004, // add sp, sp, #4
        0xf102_0013, // cps #19
        0xe08d_d000, // add sp, sp, r0
        0xe10f_0000, // mrs r0, cpsr
        0xe220_1001, // eor r1, r0, #1
        0xe121_f001, // msr cpsr_c, r1
        0xe28d_d00c, // add sp, sp, #12
        0xe121_f000, // msr cpsr_c, r0
        0xe220_1c02, // eor r1, r0, #0x200
        0xe122_f001, // msr cpsr_x, r1
        0xe122_f000, // msr cpsr_x, r0
        // The mode does not change.
        0xf10e_0193, // cpsid ai, #19
        0xf10a_0193, // cpsie ai, #19
    ];
    for profile in &profiles()[..3] {
        let mut env = looping(*profile, &to_irq_and_back);
        env.set_mode(ProcessorMode::Supervisor);
        env.cpu.spsr_irq = Psr::from_u32(0x6000_0110);
        env.cpu.regs_irq[0] = 0x100;
        for budget in (1..40).chain([1700]) {
            check(&env, budget, &|| format!("{:?}", profile.isa));
        }
    }
}

#[test]
fn saved_status_transfers_run_natively() {
    let body = [
        0xe14f_0000, // mrs r0, spsr
        0xe024_41e0, // eor r4, r4, r0, ror #3
        0xe161_f004, // msr spsr_c, r4
        0xe14f_5000, // mrs r5, spsr
        0xe162_f000, // msr spsr_x, r0
        0xe164_f004, // msr spsr_s, r4
        0xe168_f005, // msr spsr_f, r5
        0xe14f_0000, // mrs r0, spsr
        0xe084_4000, // add r4, r4, r0
        0xe369_f0d3, // msr spsr_fc, #0xd3
        0xe16f_f004, // msr spsr_fsxc, r4
    ];
    let extended = ArmFeatures::SSBS | ArmFeatures::DIT;
    for profile in profiles() {
        for features in [ArmFeatures::empty(), ArmFeatures::SSBS, extended] {
            for saved in [0, 0x6000_001f, u32::MAX, 0x5555_5555, 0xaaaa_aaaa] {
                let mut env = looping(profile, &body);
                env.set_mode(ProcessorMode::Abort);
                env.cpu.pstate_features = features;
                env.cpu.spsr_abt = Psr::from_u32(saved);
                let label = || format!("{:?} with {features:?} and {saved:#x}", profile.isa);
                check_native(&env, 1200, &label);
                for budget in 1..16 {
                    check(&env, budget, &label);
                }
            }
        }
    }
}

#[test]
fn copied_registers_and_cache_maintenance_run_natively() {
    let body = [
        0xee1d_3f90, // mrc p15, 0, r3, c13, c0, 4
        0xe084_4003, // add r4, r4, r3
        0xee1d_3f50, // mrc p15, 0, r3, c13, c0, 2
        0xe024_4263, // eor r4, r4, r3, ror #4
        0xee1d_3f70, // mrc p15, 0, r3, c13, c0, 3
        0xe084_4003, // add r4, r4, r3
        0xee0d_4f50, // mcr p15, 0, r4, c13, c0, 2
        0xee0d_3f70, // mcr p15, 0, r3, c13, c0, 3
        0x1e0d_4f90, // mcrne p15, 0, r4, c13, c0, 4
        0xee11_3f10, // mrc p15, 0, r3, c1, c0, 0
        0xe084_4003, // add r4, r4, r3
        0xee07_0f9a, // mcr p15, 0, r0, c7, c10, 4
        0xee07_0fba, // mcr p15, 0, r0, c7, c10, 5
        0xee07_0f95, // mcr p15, 0, r0, c7, c5, 4
        0xee07_0f15, // mcr p15, 0, r0, c7, c5, 0
        0xee07_0f3e, // mcr p15, 0, r0, c7, c14, 1
    ];
    for profile in &profiles()[..3] {
        for mode in [ProcessorMode::Supervisor, ProcessorMode::User] {
            let mut env = looping(*profile, &body);
            env.set_mode(mode);
            env.cpu.cp15.tpidrprw = 0x8001_2340;
            let label = || format!("{:?} in {mode:?} mode", profile.isa);
            if mode == ProcessorMode::Supervisor {
                let stats = check_native(&env, 1200, &label);
                assert_eq!(stats.system, 0, "{}: {stats:?}", label());
            }
            for budget in 1..16 {
                check(&env, budget, &label);
            }
        }
    }
    // The register numbers and operations of all maintenance instructions.
    for profile in profiles() {
        for fields in 0..0x80u32 {
            let word = 0xee07_0f10 | fields >> 3 | (fields & 7) << 5;
            let mut env = TestEnv::with_profile(profile);
            env.set_mode(ProcessorMode::Supervisor);
            env.load_words(CODE, &[word, 0xe280_0001, 0xeaff_fffe]);
            check(&env, 4, &|| format!("{:?}: {word:#010x}", profile.isa));
        }
    }
}

/// A random MRS, MSR or CPS as an A32 or a T32 instruction.
fn status_transfer(random: &mut Random, thumb: bool) -> u32 {
    let register = random.below(16);
    let fields = random.below(16);
    let saved = random.below(2);
    let effects = random.below(8);
    let mode = random.pick(&[16, 17, 18, 19, 22, 23, 26, 27, 31, 0, 20]);
    let (operation, writes_mode) = (random.below(4), random.below(2));
    match (random.below(4), thumb) {
        (0, false) => 0xe10f_0000 | saved << 22 | register << 12,
        (0, true) => 0xf3ef_8000 | saved << 20 | register << 8,
        (1, false) => 0xe120_f000 | saved << 22 | fields << 16 | register,
        (1, true) | (2, true) => 0xf380_8000 | saved << 20 | register << 16 | fields << 8,
        (2, false) => 0xe320_f000 | saved << 22 | fields << 16 | random.below(0x1000),
        (_, false) => {
            0xf100_0000 | operation << 18 | writes_mode << 17 | effects << 6 | mode * writes_mode
        }
        (_, true) => {
            0xf3af_8000 | operation << 9 | writes_mode << 8 | effects << 5 | mode * writes_mode
        }
    }
}

#[test]
fn random_status_transfers_match_the_interpreter() {
    const SEED: u64 = 0x5c_0003;
    const MODES: [ProcessorMode; 9] = [
        ProcessorMode::User,
        ProcessorMode::Fiq,
        ProcessorMode::Irq,
        ProcessorMode::Supervisor,
        ProcessorMode::Monitor,
        ProcessorMode::Abort,
        ProcessorMode::Hyp,
        ProcessorMode::Undefined,
        ProcessorMode::System,
    ];
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let virtualized = Aarch32CoreProfile::for_isa(Aarch32Isa::V7AVirt);
    for case in 0..30_000 {
        let mut profile = random.pick(&profiles());
        let mode = random.pick(&MODES);
        if mode == ProcessorMode::Hyp || random.one_in(8) {
            profile = virtualized;
        }
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        env.set_mode(mode);
        env.cpu.cp15.scr = random.below(2);
        env.cpu.cpsr.a = random.one_in(2);
        env.cpu.cpsr.i = random.one_in(2);
        env.cpu.cpsr.f = random.one_in(2);
        if random.one_in(2) {
            let masks = env.cpu.cpsr.to_u32();
            env.interrupts = random.word() & masks & (IRQ | FIQ);
        }
        if !profile.is_pre_v6() && random.one_in(3) {
            env.cpu.pstate_features = random.pick(&[ArmFeatures::SSBS, ArmFeatures::DIT]);
        }
        if let Some(saved) = env.cpu.get_current_spsr_mut() {
            *saved = Psr::from_u32(random.word());
        }
        // Values that mostly keep the mode.
        let status = env.cpu.cpsr.to_u32();
        for register in 0..15 {
            let flips = random.word() & random.pick(&[0xffff_fde0, 0x1c0, 0x3c0, u32::MAX]);
            env.cpu.regs[register] = status ^ flips;
        }
        env.cpu.cpsr.t = profile.has_thumb2() && random.one_in(2);
        let thumb = env.cpu.cpsr.t;
        let words: [u32; 3] = std::array::from_fn(|_| status_transfer(&mut random, thumb));
        if thumb {
            let mut code: Vec<u16> = words
                .iter()
                .flat_map(|word| [(word >> 16) as u16, *word as u16])
                .collect();
            code.push(0xe7fe); // b .
            env.load_halfwords(CODE, &code);
        } else {
            env.load_words(CODE, &words);
            env.load_words(CODE + 12, &[0xeaff_fffe]); // b .
        }
        check(&env, 5, &|| {
            let decoder = if thumb {
                Decoder::new_thumb()
            } else {
                Decoder::new_arm()
            };
            let decoded = words.map(|word| {
                let word = if thumb { word.rotate_left(16) } else { word };
                decoder
                    .decode_for_isa(&word.to_le_bytes(), profile.isa)
                    .map(|insn| insn.mnemonic)
            });
            format!(
                "case {case}: {words:#010x?} on {:?} in {mode:?} mode: {decoded:?}",
                profile.isa
            )
        });
    }
}
