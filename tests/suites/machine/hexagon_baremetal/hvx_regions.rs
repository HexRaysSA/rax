//! V69 HVX §§3.3 and 4.3 require the whole indexed region to fit
//! in one translation. The enabled element set can be empty.
use super::*;

const STORE_GATHER: u32 = 0x282f_c022; // VMEM(R15) = Vtmp.new
const SCATTER: u32 = 0x2f24_ca08; // vscatter(R4,M0,V10.w).w = V8
const MASKED: u32 = 0x2f84_ca28; // if (Q1) vscatter(R4,M0,V10.w).w = V8

fn fault(image: &[u8], entry: &HexagonRegisters, words: &[u32]) {
    hvx_devices::check_cpu(|| direct(image, entry), 0, image, words);
    hvx_devices::check_smir(|level| lifted(image, entry, level), 0, image, words);
}

fn success(image: &[u8], entry: &HexagonRegisters, words: &[u32], expected: &[u8]) {
    let (mut cpu, ram) = direct(image, entry);
    let mut bytes = vec![0; image.len()];
    let result = cpu.step_insn();
    assert!(matches!(result, Ok(None)), "{words:08x?} {result:?}");
    assert_eq!(cpu.current_pc(), 0x1004 + 4 * words.len() as u64);
    assert_eq!(cpu.instruction_count(), 2);
    ram.read_slice(&mut bytes, GuestAddress(0)).unwrap();
    assert!(bytes == expected, "{words:08x?} wrong CPU data");
    for level in LEVELS {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            let (mut native, ram) = direct(image, entry);
            let result = native.step_jit(level);
            assert!(
                matches!(result, Ok(None)),
                "{level:?} {words:08x?} {result:?}"
            );
            if std::env::var_os("RAX_NO_JIT").is_none() {
                let stats = native.jit_stats();
                assert_eq!(
                    (stats.native_packets, stats.fallbacks),
                    (1, 0),
                    "{level:?} {words:08x?}"
                );
            }
            assert_eq!(native.current_pc(), cpu.current_pc());
            assert_eq!(native.instruction_count(), 2);
            ram.read_slice(&mut bytes, GuestAddress(0)).unwrap();
            assert!(
                bytes == expected,
                "{level:?} {words:08x?} wrong native data"
            );
        }
        let (mut ctx, mut mem) = lifted(image, entry, level);
        step(&mut ctx, &mut mem, words, level);
        assert_eq!(ctx.insn_count, 2);
        mem.read(0, &mut bytes).unwrap();
        assert!(bytes == expected, "{level:?} {words:08x?} wrong SMIR data");
    }
}

#[test]
fn indexed_regions_check_the_last_byte_even_with_empty_masks_and_aliased_pages() {
    // All fifteen forms. Enabled lanes address only the first
    // element. Q1 is empty for the masked forms.
    // The aligned first element ends exactly on the last byte of a page.
    for (width, gather, scatter, add, masked_gather, masked_scatter) in [
        (
            2,
            0x2f04_410a,
            0x2f24_ca28,
            0x2f24_caa8,
            0x2f04_452a,
            0x2f84_caa8,
        ),
        (
            2,
            0x2f04_420a,
            0x2f24_ca48,
            0x2f24_cac8,
            0x2f04_462a,
            0x2fa4_ca28,
        ),
        (4, 0x2f04_400a, SCATTER, 0x2f24_ca88, 0x2f04_442a, MASKED),
    ] {
        for words in [
            &[gather, STORE_GATHER][..],
            &[scatter],
            &[add],
            &[masked_gather, STORE_GATHER],
            &[masked_scatter],
        ] {
            let (mut image, mut entry) = fixture(words);
            entry.r[4] = 0x4fff;
            entry.r[15] = 0x6000;
            entry.c[6] = width - 1;
            // VA 0x4000 and 0x5000 both map to PA 0x6000.
            // Gather replicates the last element. Allow just lane 0 for
            // a plain scatter so the result never depends on write order.
            // Scatter-add contributes one per lane to the same element.
            if words[0] == scatter {
                entry.v[10].fill(u32::MAX);
                entry.v[11].fill(u32::MAX);
                entry.v[10][0] = if width == 2 && scatter == 0x2f24_ca28 {
                    0xffff_0000 // two 16-bit offsets in one word
                } else {
                    0
                };
            }
            entry.v[8] = [if words[0] == add {
                if width == 2 { 0x0001_0001 } else { 1 }
            } else {
                VALUE
            }; 32];
            let at = 0x7000 - width as usize;
            image[at..0x7000].fill(0x35);
            let mut expected = image.clone();
            if words[0] == gather {
                expected[0x8000..0x8080].fill(0x35);
            } else if words[0] == scatter {
                expected[at..0x7000].copy_from_slice(&VALUE.to_le_bytes()[..width as usize]);
            } else if words[0] == add {
                // Both possible sums (0x35 + 64 or 0x35 + 32) fit
                // in the low byte, with no carry into the next byte.
                expected[at] += (128 / width) as u8;
            }
            success(&image, &entry, words, &expected);
            entry.c[6] = width;
            fault(&image, &entry, words);
        }
    }
}

#[test]
fn both_hvm_page_table_formats_use_the_selected_page_size() {
    for linear in [false, true] {
        let words = &[SCATTER];
        let (mut image, mut entry) = fixture(words);
        if linear {
            entry.r[1] = 0;
            // X-only 4 KiB code at VA 0x1000, then RW 16 KiB data
            // at VA 0x4000, Table 9-1. The zero entry ends the list.
            put(&mut image, 0x2000, 0x8000_0004);
            put(&mut image, 0x2004, 1);
            put(&mut image, 0x2008, 0x6000_0004);
            put(&mut image, 0x200c, 0x0010_0004);
        } else {
            // The first two 16 KiB table entries map VA to the same PA.
            put(&mut image, 0x2000, 0x3001);
            put(&mut image, 0x3000, 0x0800);
            put(&mut image, 0x3004, 0x4600);
            put(&mut image, 0x1004, SCATTER);
        }
        entry.r[4] = 0x4fff;
        entry.c[6] = 4;
        entry.v[8] = [VALUE; 32];
        entry.v[10] = [4; 32];
        let mut expected = image.clone();
        put(&mut expected, 0x5000, VALUE);
        success(&image, &entry, words, &expected);
        entry.r[4] = 0x7fff;
        fault(&image, &entry, words);
    }
}

#[test]
fn an_invalid_scatter_cancels_the_earlier_store_but_a_lone_gather_is_dropped() {
    let pair = &[0xa185_4600, SCATTER]; // memw(R5)=R6 before the scatter
    let (image, mut entry) = fixture(pair);
    entry.r[4] = 0x4fff;
    entry.c[6] = 4;
    fault(&image, &entry, pair);

    let lone = &[0x2f04_c00a]; // No paired .new store
    let (image, mut entry) = fixture(lone);
    entry.r[4] = 0x9000; // unmapped
    entry.c[6] = u32::MAX;
    success(&image, &entry, lone, &image);
}

#[test]
fn masked_regions_use_all_larger_directory_page_sizes_without_touching_unused_ram() {
    // HVM Table 9-4. S=2..6 selects 64 KiB, 256 KiB, 1 MiB, 4 MiB
    // and 16 MiB. The backing buffer is deliberately only 40 KiB long.
    // No enabled byte reaches beyond it. The page limit still applies.
    for size in 2..=6 {
        let words = &[MASKED];
        let (mut image, mut entry) = fixture(words);
        put(&mut image, 0x1004, MASKED);
        if size < 5 {
            put(&mut image, 0x2000, 0x3000 | size);
            put(&mut image, 0x3000, 0x0e00);
        } else {
            for index in 0..if size == 6 { 4 } else { 1 } {
                put(&mut image, 0x2000 + 4 * index, 0x0e00 | size);
            }
        }
        let span = 1u32 << (12 + 2 * size);
        entry.r[4] = 0x5fff;
        entry.c[6] = span - 0x5ffc - 1;
        entry.v[10] = [span - 0x6000; 32];
        success(&image, &entry, words, &image);
        entry.c[6] += 1;
        fault(&image, &entry, words);
    }
}
