//! System instructions that native code executes without the interpreter's
//! decoder: events, maintenance, and accesses to registers behind which the CPU
//! has more than a field.

use super::*;

const SUBS_X3_1: u32 = 0xf100_0463;
const ROUNDS: u64 = 20;

/// `word` in a loop, between instructions that keep a sum in a vector register.
fn loop_of(words: &[u32]) -> Vec<u32> {
    let mut program = vec![0x4ee1_8421]; // loop: add v1.2d, v1.2d, v1.2d
    program.extend(words);
    program.push(0x4ee2_8421); // add v1.2d, v1.2d, v2.2d
    program.push(SUBS_X3_1);
    let distance = -(program.len() as i32);
    program.push(0x5400_0001 | (distance as u32 & 0x7_ffff) << 5); // b.ne loop
    program
}

#[track_caller]
fn run(context: &str, setup: Setup, words: &[u32]) -> AArch64Cpu {
    compare(context, setup, &loop_of(words), |cpu| {
        cpu.set_x(3, ROUNDS);
        cpu.set_x(2, USER_DATA + 0x100);
    })
}

fn helped_and_interpreted(cpu: &AArch64Cpu) -> (u64, u64) {
    let stats = cpu.jit.stats.as_ref().unwrap();
    (stats.helped_instructions, stats.fallback_instructions)
}

#[test]
fn events_are_sent_and_found_inside_a_region() {
    const SEVL: u32 = 0xd503_20bf;
    const SEV: u32 = 0xd503_209f;
    const WFE: u32 = 0xd503_205f;
    for el in [0, 1] {
        let mut setup = Setup::at(el);
        // WFE at EL0 is not trapped.
        setup.sctlr |= 1 << 18;
        for (words, pending) in [
            (&[SEVL, WFE][..], false),
            (&[SEV, WFE], false),
            (&[SEV, SEV, WFE, SEVL], true),
        ] {
            let context = format!("{words:x?}, EL{el}");
            let cpu = run(&context, setup, words);
            assert!(!took_exception(&cpu), "{context}");
            assert_eq!(cpu.event_pending(), pending, "{context}");
            let helped = ROUNDS * words.len() as u64;
            assert_eq!(helped_and_interpreted(&cpu), (helped, 0), "{context}");
        }
        // Without an event, WFE ends the region and the CPU waits.
        let context = format!("WFE, EL{el}");
        let cpu = run(&context, setup, &[WFE]);
        assert!(!cpu.event_pending(), "{context}");
    }
}

/// A `DSB` waits for the other CPUs if there is a `TLBI` or `IC` to complete. In
/// either case, it is part of the region.
#[test]
fn barriers_of_a_cluster_run_inside_a_region() {
    const DSB_ISHST: u32 = 0xd503_3a9f;
    const DSB_ISH_NXS: u32 = 0xd503_3a3f;
    const TLBI_VAE1IS_X2: u32 = 0xd508_8322;
    for words in [
        &[DSB_ISHST][..],
        &[DSB_ISH_NXS],
        &[DSB_ISHST, TLBI_VAE1IS_X2, DSB_ISHST],
    ] {
        let context = format!("{words:x?}");
        let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
        let cpu = compare(&context, Setup::at(1), &loop_of(words), |cpu| {
            cpu.bind_cluster_coherency(Arc::clone(&coherency));
            cpu.set_x(3, ROUNDS);
            cpu.set_x(2, USER_DATA >> 12);
        });
        assert!(!took_exception(&cpu), "{context}");
        assert!(!cpu.jit.broadcasts_pending, "{context}");
        let helped = ROUNDS * words.len() as u64;
        assert_eq!(helped_and_interpreted(&cpu), (helped, 0), "{context}");
    }
}

#[test]
fn maintenance_and_register_accesses_keep_the_vector_registers() {
    // (words, how many of them need the CPU, name)
    for (words, needs_cpu, name) in [
        (&[0xd509_b062][..], 0, "sys #1, c11, c0, #3, x2"),
        (&[0xd508_7ec2], 0, "dc cigdsw, x2"),
        (&[0xd529_b064], 0, "sysl x4, #1, c11, c0, #3"),
        (&[0xd528_711f], 0, "sysl xzr, #0, c7, c1, #0"),
        (&[0xd508_8722], 1, "tlbi vae1, x2"),
        (&[0xd508_871f], 1, "tlbi vmalle1"),
        (&[0xd508_751f], 1, "ic iallu"),
        (&[0xd50b_7522], 1, "ic ivau, x2"),
        (
            &[0xd508_7802, 0xd538_7404],
            2,
            "at s1e1r, x2; mrs x4, par_el1",
        ),
        (
            &[0xd508_7862, 0xd538_7404],
            2,
            "at s1e0w, x2; mrs x4, par_el1",
        ),
        (&[0xd518_d022], 1, "msr contextidr_el1, x2"),
        (
            &[0xd519_b042, 0xd539_b044],
            2,
            "msr s3_1_c11_c0_2, x2; mrs x4, s3_1_c11_c0_2",
        ),
    ] {
        let cpu = run(name, Setup::at(1), words);
        assert!(!took_exception(&cpu), "{name}");
        let (helped, interpreted) = helped_and_interpreted(&cpu);
        assert_eq!((helped, interpreted), (ROUNDS * needs_cpu, 0), "{name}");
    }
}

#[test]
fn system_operations_are_undefined_at_el0() {
    for word in [0xd509_b062, 0xd529_b064, 0xd508_871f] {
        let context = format!("{word:#010x}");
        let cpu = run(&context, Setup::at(0), &[word]);
        assert!(took_exception(&cpu), "{context}");
        assert_eq!(exception_class(&cpu), EC_UNKNOWN, "{context}");
        assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}: ELR");
    }
}
