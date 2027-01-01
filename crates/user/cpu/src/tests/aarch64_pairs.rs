//! Loads and stores of two registers by AArch64 threads that run at the same time.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};

use rax_core::extensions::{aarch64, x86_64};
use rax_isa_arm::aarch64::cpu::AArch64Config;
use rax_model_arm::common::cpu::ArmCpu;
use rax_model_arm::common::features::ArmFeatures;
use rax_user_core::mm::AddressSpace;

use super::{A64_SVC_0, A64Exit, A64UserCpu, CODE, DATA, space, words};

const MVN_X2: u32 = 0xaa22_03e2;
const DUP_V2_W2: u32 = 0x0e04_0c42; // dup v2.2s, w2
const FMOV_W4_S4: u32 = 0x1e26_0084;
const FMOV_W5_S5: u32 = 0x1e26_00a5;
const EOR_X6_X4_X5: u32 = 0xca05_0086;
const ORR_X7_X6: u32 = 0xaa06_00e7; // orr x7, x7, x6
const SUBS_X0_1: u32 = 0xf100_0400;
const NOP: u32 = 0xd503_201f;

/// `B.NE` to the instruction `count` words before it.
fn branch_back(count: usize) -> u32 {
    let offset = (count as u32).wrapping_neg() & 0x7_ffff;
    0x5400_0001 | offset << 5
}

/// Two registers that a thread stores and another one loads.
struct Pair {
    name: &'static str,
    /// The words that store X2 or V2 twice at the address in X1.
    store: u32,
    /// The words that load X4 and X5, or V4 and V5, from the address in X1.
    load: u32,
    /// Offsets in 16 aligned bytes that keep both registers in them.
    offsets: &'static [u64],
}

const PAIRS: [Pair; 9] = [
    Pair {
        name: "sttp x, ldtp x",
        store: 0xe900_0822,
        load: 0xe940_1424,
        offsets: &[0],
    },
    Pair {
        name: "stp x, ldp x",
        store: 0xa900_0822,
        load: 0xa940_1424,
        offsets: &[0],
    },
    Pair {
        name: "stnp x, ldnp x",
        store: 0xa800_0822,
        load: 0xa840_1424,
        offsets: &[0],
    },
    Pair {
        name: "stp w, ldp w",
        store: 0x2900_0822,
        load: 0x2940_1424,
        offsets: &[0, 4, 6, 8],
    },
    Pair {
        name: "stp w, ldpsw",
        store: 0x2900_0822,
        load: 0x6940_1424,
        offsets: &[4],
    },
    Pair {
        name: "stp s, ldp s",
        store: 0x2d00_0822,
        load: 0x2d40_1424,
        offsets: &[0, 4],
    },
    Pair {
        name: "stilp x, ldiapp x",
        store: 0xd902_1822,
        load: 0xd945_1824,
        offsets: &[0],
    },
    Pair {
        name: "stilp w, ldiapp w",
        store: 0x9902_1822,
        load: 0x9945_1824,
        offsets: &[0, 4],
    },
    Pair {
        name: "stp x, ldiapp x",
        store: 0xa900_0822,
        load: 0xd945_1824,
        offsets: &[0],
    },
];

/// Whether the thread that stores and the one that loads have native code.
#[cfg(feature = "smir-jit")]
const NATIVE_THREADS: [(bool, bool); 4] =
    [(true, true), (true, false), (false, true), (false, false)];
#[cfg(not(feature = "smir-jit"))]
const NATIVE_THREADS: [(bool, bool); 1] = [(false, false)];

fn thread(space: &AddressSpace, pc: u64, address: u64, native: bool) -> A64UserCpu {
    let config = AArch64Config {
        features: ArmFeatures::armv8_4_base() | ArmFeatures::RCPC3,
        ..AArch64Config::v8_2()
    };
    let mut cpu = A64UserCpu::with_config(space, config);
    let core = cpu.core_mut();
    #[cfg(feature = "smir-jit")]
    core.set_jit_enabled(native);
    #[cfg(not(feature = "smir-jit"))]
    assert!(!native, "this build has no native code");
    core.set_pc(pc);
    core.set_x(1, address);
    cpu
}

/// Run the loop at `pc` until it has native code, which the first passes do not have,
/// and go back to its start.
fn warm_up(cpu: &mut A64UserCpu, pc: u64, native: bool) {
    cpu.core_mut().set_x(0, 1 << 10);
    assert!(!matches!(cpu.run(1 << 20), A64Exit::Yield));
    assert_eq!(cpu.core().get_x(0), 0);
    #[cfg(feature = "smir-jit")]
    assert_eq!(cpu.core().has_native_code_of(CODE), native);
    #[cfg(not(feature = "smir-jit"))]
    let _ = native;
    cpu.core_mut().set_pc(pc);
}

/// `FEAT_LSE2` makes two registers in 16 aligned bytes one access for all threads: the
/// accessor `Mem` in `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`. A
/// thread that stores equal registers is therefore never seen with different ones.
#[test]
fn registers_in_16_aligned_bytes_are_one_access_for_other_threads() {
    compare_registers_of_stores();
}

/// Two words are one doubleword without the instructions for quadwords, too.
#[cfg(target_arch = "x86_64")]
#[test]
fn words_in_16_aligned_bytes_are_one_access_without_avx() {
    x86_64::without(
        x86_64::Extensions::NEWER_THAN_WESTMERE,
        compare_registers_of_stores,
    );
}

fn compare_registers_of_stores() {
    // An AArch64 host without the feature has no such instruction for native code.
    if cfg!(target_arch = "aarch64") && !aarch64::host().contains(aarch64::Extensions::LSE2) {
        return;
    }
    // Two doublewords need instructions that come with AVX.
    let has_quadwords =
        cfg!(not(target_arch = "x86_64")) || x86_64::host().contains(x86_64::Extensions::AVX);

    let mut different = Vec::new();
    for pair in PAIRS {
        let writer = [
            MVN_X2,
            DUP_V2_W2,
            pair.store,
            SUBS_X0_1,
            branch_back(4),
            A64_SVC_0,
        ];
        let is_vector = pair.load >> 26 & 1 != 0;
        let [first, second] = if is_vector {
            [FMOV_W4_S4, FMOV_W5_S5]
        } else {
            [NOP; 2]
        };
        let reader = [
            pair.load,
            first,
            second,
            EOR_X6_X4_X5,
            ORR_X7_X6,
            SUBS_X0_1,
            branch_back(6),
            A64_SVC_0,
        ];
        if pair.offsets == [0] && !has_quadwords {
            continue;
        }
        let shared = space(&words(&[&writer[..], &reader].concat()));
        let reader_pc = CODE + 4 * writer.len() as u64;
        for &offset in pair.offsets {
            for (writes_natively, reads_natively) in NATIVE_THREADS {
                let address = DATA + 0x40 + offset;
                shared.write(DATA + 0x40, &[0; 32]).unwrap();
                let mut writer = thread(&shared, CODE, address, writes_natively);
                let mut reader = thread(&shared, reader_pc, address, reads_natively);
                warm_up(&mut writer, CODE, writes_natively);
                warm_up(&mut reader, reader_pc, reads_natively);
                writer.core_mut().set_x(0, u64::MAX);
                let loads = if reads_natively { 300_000 } else { 20_000 };
                reader.core_mut().set_x(0, loads);

                let (start, done) = (&Barrier::new(2), &AtomicBool::new(false));
                std::thread::scope(|scope| {
                    let shared = &shared;
                    let writer = &mut writer;
                    scope.spawn(move || {
                        let _participant = shared.ebr_domain().register();
                        start.wait();
                        while !done.load(Ordering::Relaxed) {
                            assert_eq!(writer.run(1 << 12), A64Exit::Yield);
                        }
                    });
                    let _participant = shared.ebr_domain().register();
                    start.wait();
                    while reader.run(1 << 20) == A64Exit::Yield {}
                    done.store(true, Ordering::Relaxed);
                });
                let core = reader.core();
                assert_eq!(core.get_x(0), 0, "{}: all loads", pair.name);
                if core.get_x(7) != 0 {
                    let natively = [writes_natively, reads_natively];
                    different.push(format!("{} at {offset}, native {natively:?}", pair.name));
                }
            }
        }
    }
    assert!(different.is_empty(), "{different:#?}");
}
