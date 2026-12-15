//! V69 HVX §§3.4 and 3.6. A device access is a precise VMEM
//! address error, even with a RAM mapping behind the device.
use super::*;

const GATHER: &[u32] = &[0x2f04_4001, 0x2826_c022]; // vgather(R4,M0,V1.w) and VMEM(R6)
const ACCESS: &[&[u32]] = &[
    &[0x2804_c000],              // V0=vmem(R4)
    &[0x2824_c000],              // vmem(R4)=V0
    &[0x2884_c000],              // if (Q0) vmem(R4)=V0, all bytes disabled
    &[0x2804_4046, 0x2825_c006], // V6.tmp=vmem(R4), vmem(R5)=V6
    &[0x2f24_c102],              // vscatter(R4,M0,V1.w).w=V2
    &[0x2f24_c182],              // vscatter(R4,M0,V1.w).w+=V2
    GATHER,
];

pub(super) fn check_cpu(
    make: impl Fn() -> (HexagonVcpu, Arc<GuestMemoryMmap>),
    base: u64,
    image: &[u8],
    words: &[u32],
) {
    for mode in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let (mut cpu, ram) = make();
        let entry = regs(&cpu);
        let count = cpu.instruction_count();
        let result = if let Some(level) = mode {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let result = cpu.step_jit(level);
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    let stats = cpu.jit_stats();
                    assert_eq!(
                        (stats.compilations, stats.fallbacks, stats.native_packets),
                        (1, 0, 0),
                        "{level:?} {words:08x?}"
                    );
                }
                result
            }
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            {
                let _ = level;
                break;
            }
        } else {
            cpu.step_insn()
        };
        assert!(
            matches!(result, Ok(Some(VcpuExit::Exception(0x26)))),
            "{mode:?} {words:08x?} {result:?}"
        );
        let after = regs(&cpu);
        assert_eq!(cpu.instruction_count(), count);
        assert_eq!(after.r, entry.r);
        assert_eq!(after.c, entry.c);
        assert_eq!(after.p, entry.p);
        assert_eq!(after.v, entry.v);
        assert_eq!(after.q, entry.q);
        let mut bytes = vec![0; image.len()];
        ram.read_slice(&mut bytes, GuestAddress(base)).unwrap();
        assert!(bytes == image, "{words:08x?} leaked a CPU write");
    }
}

pub(super) fn check_smir(
    make: impl Fn(OptLevel) -> (SmirContext, FlatMemory),
    base: u64,
    image: &[u8],
    words: &[u32],
) {
    for level in LEVELS {
        let (mut ctx, mut mem) = make(level);
        let pc = ctx.pc;
        let count = ctx.insn_count;
        let ArchRegState::Hexagon(entry) = ctx.arch_regs.clone() else {
            unreachable!()
        };
        let result = run(&mut ctx, &mut mem, words, level);
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::Interrupt { vector: 0x26 })
            ),
            "{level:?} {words:08x?} {result:?}"
        );
        assert_eq!(ctx.pc, pc);
        assert_eq!(ctx.insn_count, count);
        let ArchRegState::Hexagon(after) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(after.r, entry.r);
        assert_eq!(after.v, entry.v);
        assert_eq!(after.q, entry.q);
        let mut bytes = vec![0; image.len()];
        mem.read(base, &mut bytes).unwrap();
        assert!(bytes == image, "{words:08x?} leaked a SMIR write");
    }
}

#[test]
fn physical_device_apertures_preempt_ram_even_across_a_vector_boundary() {
    for device in [0xf000_0000u32, 0xf000_1000] {
        let base = u64::from(device - 0x1000);
        let image = vec![0xa5; 0x2000];
        let split = &[0x7800_46e8, 0x2824_c0e0][..]; // R8=#55 and vmemu(R4)=V0
        for &words in ACCESS.iter().chain([&split]) {
            let mut entry = HexagonRegisters::default();
            entry.set_pc(0x1000);
            entry.r[4] = if words == split { device - 64 } else { device };
            entry.r[5] = device + 128;
            entry.r[6] = device + 128;
            entry.c[6] = 3;
            entry.v[2] = [1; 32];
            check_cpu(
                || {
                    let ram = Arc::new(
                        GuestMemoryMmap::from_ranges(&[
                            (GuestAddress(0), 0x2000),
                            (GuestAddress(base), image.len()),
                        ])
                        .unwrap(),
                    );
                    ram.write_slice(&image, GuestAddress(base)).unwrap();
                    for (i, &word) in words.iter().enumerate() {
                        ram.write_obj(word.to_le(), GuestAddress(0x1000 + i as u64 * 4))
                            .unwrap();
                    }
                    let mut cpu =
                        HexagonVcpu::new(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
                    cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                    (cpu, ram)
                },
                base,
                &image,
                words,
            );
            check_smir(
                |_| {
                    let mut mem = FlatMemory::with_base(base, image.len());
                    mem.load(0, &image);
                    (context(&entry), mem)
                },
                base,
                &image,
                words,
            );
        }
    }
}

#[test]
fn device_mapping_or_physical_alias_rejects_vector_access_before_publication() {
    for &words in ACCESS {
        for page in [0x6700, 0xf000_0600, 0xf000_1600, 0xab00_0600] {
            let (mut image, mut before) = fixture(words);
            put(&mut image, 0x3010, page);
            before.c[6] = 3;
            before.r[6] = 0x5000;
            before.v[2] = [1; 32];
            check_cpu(|| direct(&image, &before), 0, &image, words);
            check_smir(|level| lifted(&image, &before, level), 0, &image, words);
        }
    }
}

#[test]
fn linear_map_device_attribute_is_checked_for_both_transfer_directions() {
    // HVM Table 9-1. The linked format encodes C in bits 27:24 of
    // the low word. VA 0x1000 maps to executable RAM at 0x4000.
    for words in [&[0x2804_c000][..], &[0x2824_c000]] {
        let (mut image, mut before) = fixture(words);
        before.r[1] = 0;
        put(&mut image, 0x2000, 0x8000_0004);
        put(&mut image, 0x2004, 1);
        put(&mut image, 0x2008, 0x6400_0006);
        put(&mut image, 0x200c, 4);
        check_cpu(|| direct(&image, &before), 0, &image, words);
        check_smir(|level| lifted(&image, &before, level), 0, &image, words);
    }
}

#[test]
fn second_page_and_gather_destination_are_checked_independently() {
    for words in [&[0x7800_46e8, 0x2824_c0e0][..], &[0x2804_c0e0], GATHER] {
        let (mut image, mut before) = fixture(words);
        put(&mut image, 0x3014, 0x8700); // Device Access
        before.r[4] = if words == GATHER { 0x4000 } else { 0x4fc0 };
        before.r[6] = 0x5000;
        before.c[6] = 3;
        before.v[0] = [u32::MAX; 32];
        check_cpu(|| direct(&image, &before), 0, &image, words);
        check_smir(|level| lifted(&image, &before, level), 0, &image, words);
    }
}

#[test]
fn uncached_vector_and_scalar_device_access_remain_legal() {
    // HVM Table 9-5. C=6 is uncached, C=4 is Device Access. A
    // naturally aligned VMEMU must not probe the next device page.
    for (word, pte) in [(0x2804_c0e0, 0x6780), (LOAD, 0x6700)] {
        let (mut image, mut before) = fixture(&[word]);
        before.r[4] = 0x4f80;
        put(&mut image, 0x3010, pte);
        put(&mut image, 0x3014, 0x8700);
        put(&mut image, 0x6f80, DATA);
        let (mut cpu, _) = direct(&image, &before);
        assert!(cpu.step_insn().unwrap().is_none());
        let expected = regs(&cpu);
        if word == LOAD {
            assert_eq!(expected.r[3], DATA);
        } else {
            assert_eq!(expected.v[0][0], DATA);
        }
        let ArchRegState::Hexagon(reference) = context(&expected).arch_regs else {
            unreachable!()
        };
        for level in LEVELS {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let (mut native, _) = direct(&image, &before);
                assert!(native.step_jit(level).unwrap().is_none());
                assert_eq!(
                    native.jit_stats().native_packets,
                    u64::from(std::env::var_os("RAX_NO_JIT").is_none())
                );
                assert_eq!(regs(&native).r, expected.r);
                assert_eq!(regs(&native).v, expected.v);
            }
            let (mut ctx, mut mem) = lifted(&image, &before, level);
            step(&mut ctx, &mut mem, &[word], level);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r, reference.r);
            assert_eq!(h.v, reference.v);
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn cached_vector_transfer_rechecks_the_mapping_and_preserves_prior_badva() {
    // All attempts use the same VA and packet. The first fault supplies
    // GBADVA, the second is a VMEM address error, and the third succeeds.
    let (mut image, before) = fixture(&[
        0x780c_c000, // R0=#0x1800
        0x5480_c008, // vmsetvec
        0x2804_c000, // V0=vmem(R4)
    ]);
    put(&mut image, 0x4808, 0x5480_c218); // vmgetregs
    put(&mut image, 0x480c, 0x5480_c004); // vmrte
    for level in LEVELS {
        let (mut cpu, mem) = direct(&image, &before);
        for _ in 0..2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        for (pte, cause) in [(0x6400u32, 0x22), (0x6700, 0x26)] {
            mem.write_obj(pte.to_le(), GuestAddress(0x3010)).unwrap();
            let count = cpu.instruction_count();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(cpu.current_pc(), 0x1808);
            assert_eq!(cpu.instruction_count(), count);
            assert_eq!(regs(&cpu).v, before.v);
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(&regs(&cpu).r[..4], &[0x100c, cause, 0, 0x4000]);
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.current_pc(), 0x100c);
        }
        mem.write_obj(0x6780u32.to_le(), GuestAddress(0x3010))
            .unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(cpu.current_pc(), 0x1010);
        assert_eq!(regs(&cpu).v[0][0], DATA);
        assert_eq!(cpu.instruction_count(), 8);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            let stats = cpu.jit_stats();
            assert_eq!(
                (
                    stats.compilations,
                    stats.cache_hits,
                    stats.native_packets,
                    stats.fallbacks
                ),
                (1, 2, 1, 0)
            );
        }
    }
}
