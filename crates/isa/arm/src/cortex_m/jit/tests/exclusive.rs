//! Exclusive accesses whose reservation native code defers.

use super::super::kind::Features;
use super::super::plan::{Loc, Mode, Size, discover};
use super::runtime::run_both;
use super::*;

/// The register with the address of the exclusive accesses.
const BASE: u8 = 1;
const SIZES: [u8; 3] = [1, 2, 4];

/// LDREX, LDREXH or LDREXB of R0.
fn load(size: u8) -> [u16; 2] {
    match size {
        1 => [0xE8D1, 0x0F4F],
        2 => [0xE8D1, 0x0F5F],
        _ => [0xE851, 0x0F00],
    }
}

/// STREX, STREXH or STREXB of `R[t]` with the status in `R[d]`.
fn store(size: u8, d: u16, t: u16) -> [u16; 2] {
    match size {
        1 => [0xE8C1, t << 12 | 0x0F40 | d],
        2 => [0xE8C1, t << 12 | 0x0F50 | d],
        _ => [0xE841, t << 12 | d << 8],
    }
}

/// Replaces [`LOAD`], [`STORE`] and [`LAST`] in `template`.
fn program(template: &[u16], size: u8) -> Vec<u16> {
    let mut code = Vec::new();
    for &half in template {
        match half {
            LOAD => code.extend(load(size)),
            STORE_0 => code.extend(store(size, 2, 0)),
            STORE_5 => code.extend(store(size, 2, 5)),
            LAST => code.extend(store(size, 6, 4)),
            half => code.push(half),
        }
    }
    code
}

// Placeholders of 32-bit instructions, which no template contains.
/// Loads R0.
const LOAD: u16 = 0xF800;
/// Stores R0 with the status in R2.
const STORE_0: u16 = 0xF801;
/// Stores R5 with the status in R2.
const STORE_5: u16 = 0xF802;
/// Stores R4 with the status in R6, which shows the state of the monitor.
const LAST: u16 = 0xF803;

/// `retry: load; adds r0, #1; store; cmp r2, #0; bne retry`.
const ADD: [u16; 7] = [LOAD, 0x3001, STORE_0, 0x2A00, 0xD1F8, LAST, BKPT];
/// The larger of the value and R4, with a conditional move.
const MAXIMUM: [u16; 9] = [
    LOAD, 0x42A0, // cmp r0, r4
    0xBFB8, // it lt
    0x4620, // movlt r0, r4
    STORE_0, 0x2A00, // cmp r2, #0
    0xD1F6, // bne retry
    LAST, BKPT,
];
/// A compare-and-swap that leaves the reservation behind if it fails.
const SWAP: [u16; 8] = [
    LOAD, 0x42A0, // cmp r0, r4
    0xD103, // bne out
    STORE_5, 0x2A00, // cmp r2, #0
    0xD1F7, // bne retry
    LAST,   // out
    BKPT,
];
/// The same with a CLREX on the failing path.
const SWAP_CLEARING: [u16; 11] = [
    LOAD, 0x42A0, // cmp r0, r4
    0xD104, // bne fail
    STORE_5, 0x2A00, // cmp r2, #0
    0xD1F7, // bne retry
    0xE001, // b end
    0xF3BF, 0x8F2F, // fail: clrex
    LAST,   // end
    BKPT,
];
/// Waits until the value is 0.
const LOCK: [u16; 8] = [
    LOAD, 0x2800, // cmp r0, #0
    0xD1FB, // bne retry
    STORE_5, 0x2A00, // cmp r2, #0
    0xD1F7, // bne retry
    LAST, BKPT,
];
/// Loads another word if the value differs from R4, which can leave the region.
const SWAP_OR_LOAD: [u16; 10] = [
    LOAD, 0x42A0, // cmp r0, r4
    0xD001, // beq store
    0x688F, // ldr r7, [r1, #8]
    0xE003, // b end
    STORE_5, 0x2A00, // store: cmp r2, #0
    0xD1F5, // bne retry
    LAST,   // end
    BKPT,
];
/// Two updates, the first of which is not finished.
const NESTED: [u16; 9] = [
    0xE851, 0x0F02, // ldrex r0, [r1, #8]
    LOAD, 0x3001, // adds r0, #1
    STORE_0, 0xE841, 0x3602, // strex r6, r3, [r1, #8]
    LAST, BKPT,
];

const PROGRAMS: [&[u16]; 7] = [
    &ADD,
    &MAXIMUM,
    &SWAP,
    &SWAP_CLEARING,
    &LOCK,
    &SWAP_OR_LOAD,
    &NESTED,
];

/// The numbers of LDREX and STREX instructions of the region at [`CODE`] that
/// work without the monitor.
fn deferred(code: &[u16], size: Size) -> (usize, usize) {
    let mut cpu = new_cpu(CortexMVariant::CortexM4);
    write_code(&mut cpu, CODE, code);
    let features = Features {
        thumb2: true,
        dsp: true,
    };
    let entry = Loc { pc: CODE, it: 0 };
    let plan = discover(
        cpu.memory(),
        entry,
        features,
        Mode::default(),
        size,
        &cpu.stops,
    )
    .unwrap();
    let count = |test: &dyn Fn(Loc) -> bool| plan.insns.keys().filter(|&&loc| test(loc)).count();
    (
        count(&|loc| plan.deferrals.defers(loc)),
        count(&|loc| plan.deferrals.completes(loc)),
    )
}

#[test]
fn common_sequences_do_not_use_the_monitor() {
    for (index, template) in PROGRAMS.into_iter().enumerate() {
        for size in SIZES {
            let code = program(template, size);
            assert_eq!(deferred(&code, Size::Full), (1, 1), "program {index}");
            // A run can stop between any two instructions of these regions.
            assert_eq!(deferred(&code, Size::Steps), (0, 0), "program {index}");
        }
    }
}

/// The STREX of these programs needs the monitor.
#[test]
fn other_sequences_use_the_monitor() {
    let templates: [&[u16]; 8] = [
        &[LOAD, 0x6048, STORE_0, BKPT],         // str r0, [r1, #4]
        &[LOAD, 0x6848, STORE_0, BKPT],         // ldr r0, [r1, #4]
        &[LOAD, 0x3104, STORE_0, BKPT],         // adds r1, #4
        &[LOAD, 0xF3BF, 0x8F2F, STORE_0, BKPT], // clrex
        &[LOAD, 0xE841, 0x0201, BKPT],          // strex r2, r0, [r1, #4]
        &[LOAD, 0xBF08, STORE_0, BKPT],         // it eq
        &[LOAD, 0x4798, STORE_0, BKPT],         // blx r3
        // cbz r3 jumps to the STREX around the LDREX.
        &[0xB10B, LOAD, STORE_0, BKPT],
    ];
    for (index, template) in templates.into_iter().enumerate() {
        for size in SIZES {
            let code = program(template, size);
            assert_eq!(deferred(&code, Size::Full), (0, 0), "program {index}");
        }
    }
}

/// Whether the monitor of `cpu` holds `address`. Keeps the reservation.
fn reservation(cpu: &mut CortexMCpu, address: u32, size: u8) -> bool {
    let held = cpu.memory_mut().check_exclusive(address.into(), size);
    if held {
        cpu.memory_mut().mark_exclusive(address.into(), size);
    }
    held
}

/// Every program, with values that match and values that do not, aligned or
/// not, stopped after every number of instructions.
#[test]
fn deferred_reservations_match_the_interpreter() {
    let mut random = Random::new(0xCA5);
    for (index, template) in PROGRAMS.into_iter().enumerate() {
        for size in SIZES {
            let code = program(template, size);
            for trial in 0..60 {
                let mut pair = Pair::new(CortexMVariant::CortexM4);
                pair.prepare(&mut random, &code);
                pair.enter(CODE, 0);
                pair.native.jit.as_mut().unwrap().verify = trial % 3 == 0;
                let address = DATA + [0, 4, 0xFFC, 0xFF8, 1, 2][random.below(6) as usize];
                pair.set(BASE, address);
                let value = [0, 1, 0x7FFF_FFFF, random.next()][random.below(4) as usize];
                pair.both(|cpu| cpu.memory_mut().write_u32(address.into(), value).unwrap());
                if random.below(2) == 0 {
                    let mask = u32::MAX >> (32 - 8 * u32::from(size));
                    pair.set(4, value & mask);
                }
                let limit = 1 + u64::from(random.below(14));
                let context = || format!("program {index} size {size} trial {trial}");
                for _ in 0..12 {
                    if pair.run_described(limit, context).stop.is_some() {
                        break;
                    }
                    if trial % 2 == 0 {
                        assert_eq!(
                            reservation(&mut pair.native, address, size),
                            reservation(&mut pair.interpreted, address, size),
                            "reservation (native left) {}",
                            context()
                        );
                    }
                }
            }
        }
    }
}

/// The interpreter executes a STREX that changes compiled code, with the
/// reservation of an LDREX that native code executed.
#[test]
fn refused_stores_keep_the_reservation() {
    for verify in [false, true] {
        let mut pair = Pair::m4(&[
            0xE851, 0x0F00, // loop: ldrex r0, [r1]
            0x3001, // adds r0, #1
            0xE841, 0x0200, // strex r2, r0, [r1]
            0x4414, // add r4, r2
            0x3300, // adds r3, #0, whose immediate grows
            0xBF00, // nop
            0x3D01, // subs r5, #1
            0xD1F5, // bne loop
            BKPT,
        ]);
        pair.native.jit.as_mut().unwrap().verify = verify;
        pair.set(BASE, CODE + 12);
        pair.set(3, 0);
        pair.set(4, 0);
        pair.set(5, 40);
        while pair.run(1000).stop.is_none() {}
        assert_eq!(pair.native.regs[3], (1..=40).sum::<u32>());
        assert_eq!(pair.native.regs[4], 0, "every STREX succeeds");
        assert_eq!(stats(&pair.native).failed, 0);
    }
}

/// The host reserves memory after native code cleared the monitor. Native code
/// has to clear it again, with a CLREX and with a deferred LDREX.
#[test]
fn reservations_of_the_host_are_cleared() {
    // ldrex r0, [r1, #8]; cmp r0, r4; bne .+6; strex r2, r5, [r1, #8]; nop
    let deferred = [0xE851, 0x0F02, 0x42A0, 0xD101, 0xE841, 0x5202, NOP];
    for clear in [&[0xF3BF, 0x8F2F][..], &deferred] {
        let mut code = vec![0x3301]; // adds r3, #1
        code.extend(clear);
        code.extend(program(&[LAST, BKPT], 4)); // strex r6, r4, [r1]
        for expected in [0, 1] {
            let mut pair = Pair::m4(&code);
            pair.set(BASE, DATA);
            pair.set(4, expected);
            for _ in 0..4 {
                pair.enter(CODE, 0);
                pair.both(|cpu| cpu.memory_mut().mark_exclusive(DATA.into(), 4));
                assert!(run_both(&mut pair, 100).contains("Breakpoint"));
                assert_eq!(pair.interpreted.regs[6], 1, "{clear:x?}");
            }
        }
    }
}

/// An LDREX behind the memory faults like in the interpreter, also while
/// another reservation is held.
#[test]
fn refused_loads_fault_precisely() {
    for size in SIZES {
        let mut code = vec![0xE853, 0x7F00]; // ldrex r7, [r3]
        code.extend(program(&ADD, size));
        let mut pair = Pair::m4(&code);
        pair.set(3, DATA);
        pair.set(BASE, MEMORY_SIZE as u32);
        let progress = pair.run(100);
        assert_eq!(progress.steps, 2);
        assert!(progress.stop.unwrap().result.is_err());
        assert_eq!(
            reservation(&mut pair.native, DATA, 4),
            reservation(&mut pair.interpreted, DATA, 4)
        );
    }
}

/// A loop of atomic additions only leaves native code at its end, and other
/// stores to the page stay direct.
#[test]
fn atomic_loops_stay_native() {
    let mut code = program(&ADD[..5], 4);
    code.extend([
        0x6088, // str r0, [r1, #8]
        0x3D01, // subs r5, #1
        0xD1F5, // bne loop
        BKPT,
    ]);
    let mut pair = Pair::m4(&code);
    pair.set(BASE, DATA);
    pair.set(5, 1000);
    let progress = pair.run(100_000);
    assert_eq!(progress.steps, 8 * 1000 + 1);
    let stats = stats(&pair.native);
    assert_eq!((stats.native, stats.failed), (8 * 1000, 0), "{stats:?}");
    let page = DATA & !0xFFF;
    assert!(
        pair.native
            .jit
            .as_mut()
            .unwrap()
            .tlb
            .write
            .host(page)
            .is_some()
    );
}
