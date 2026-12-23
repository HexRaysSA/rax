use super::*;
#[cfg(target_arch = "x86_64")]
use std::ffi::c_void;

fn hash_hex(data: &[u8]) -> String {
    hex(Sha256::digest(data))
}

/// Byte `i` of the length vectors below.
fn pattern(length: usize) -> Vec<u8> {
    (0..length).map(|i| (i * 7 + 3) as u8).collect()
}

/// A fixed-seed xorshift64 stream.
fn random_bytes(length: usize) -> Vec<u8> {
    let mut x = 0x5241_585f_5348_4132u64;
    (0..length)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

#[test]
fn fips_180_vectors() {
    let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    for (message, expected) in [
        (
            b"".as_slice(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc".as_slice(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            long.as_slice(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ] {
        assert_eq!(hash_hex(message), expected);
    }
    assert_eq!(
        hash_hex(&vec![b'a'; 1_000_000]),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

/// Expected values come from Python's `hashlib`.
#[test]
fn padding_boundaries() {
    for (length, expected) in [
        (
            1,
            "084fed08b978af4d7d196a7446a86b58009e636b611db16211b65a9aadff29c5",
        ),
        (
            55,
            "e7313d333c272e639f790978283f9eb392e843d0f29b7016828bb1daa4aac70b",
        ),
        (
            56,
            "4324d65f3c103567f5589c710bc08f8523f929a9272e3af36fc968e52abc6c27",
        ),
        (
            57,
            "35df609437dcfea3279283ab79fd554e2bf78f8f7ae2de532d8ee300b09e8f73",
        ),
        (
            63,
            "81c80242132f230c3bd41b3e63bbcff16107339549214a99614ff26664625055",
        ),
        (
            64,
            "39e3d7b6b5d075d37d053ad89b24b41bef4f3c29760c84447cab3f3be1882241",
        ),
        (
            65,
            "aacca6ff74fdbb296d165a45cecfa04e5127bc008770fbbdd48006f2d2fae95e",
        ),
        (
            119,
            "9ce7368e4daf32341631b492e80359dc9f594b48453cd0dd5bf0b19279cc177e",
        ),
        (
            120,
            "7836b787757e95e58b3ca5aec90b1b004e8deba1e50e9675af9cabf1a13a04b5",
        ),
        (
            128,
            "d2742f1f4ac6bb7ca2b239ee18402ba8b3f9f8e652d2a72973c2b9ba11c08cf6",
        ),
    ] {
        assert_eq!(hash_hex(&pattern(length)), expected, "length {length}");
    }
}

#[test]
fn splitting_the_input_does_not_change_the_digest() {
    for length in 0..=128 {
        let data = pattern(length);
        let expected = Sha256::digest(&data);
        for split in 0..=length {
            let mut hasher = Sha256::new();
            hasher.update(&data[..split]);
            hasher.update([]);
            hasher.update(&data[split..]);
            assert_eq!(hasher.finalize(), expected, "length {length} split {split}");
        }
    }

    let data = random_bytes(4096);
    let expected = Sha256::digest(&data);
    for step in [1, 3, 63, 64, 65, 127, 1000] {
        let mut hasher = Sha256::new();
        for part in data.chunks(step) {
            hasher.update(part);
        }
        assert_eq!(hasher.finalize(), expected, "step {step}");
    }
}

/// Compares one host-specific function with the portable one, from an arbitrary
/// state and for every small block count, at an unaligned address.
///
/// A host without the instructions must report that and leave the state alone.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
fn check_host_function(name: &str, compress: fn(&mut [u32; 8], &[[u8; BLOCK]]) -> bool) {
    const START: [u32; 8] = [
        0xffff_ffff,
        0,
        0x8000_0000,
        1,
        0x7fff_ffff,
        0xdead_beef,
        0x0102_0304,
        0xaaaa_5555,
    ];
    let data = random_bytes(BLOCK * 257 + 1);
    let blocks = data[1..].as_chunks::<BLOCK>().0;

    for count in (0..=17).chain([256, 257]) {
        let mut actual = START;
        if !compress(&mut actual, &blocks[..count]) {
            assert_eq!(actual, START, "{name}");
            eprintln!("{name} was not compared: this host lacks the instructions");
            return;
        }
        let mut expected = START;
        portable::compress(&mut expected, &blocks[..count]);
        assert_eq!(actual, expected, "{name}, {count} blocks");
    }

    // Carries and sign extension show up in saturated words.
    for byte in [0x00, 0x7f, 0x80, 0xff] {
        let blocks = [[byte; BLOCK]; 3];
        let mut actual = START;
        assert!(compress(&mut actual, &blocks));
        let mut expected = START;
        portable::compress(&mut expected, &blocks);
        assert_eq!(actual, expected, "{name}, blocks of {byte:#04x}");
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_sha_extensions_match_the_portable_function() {
    check_host_function("x86 SHA", x86::sha::compress);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_matches_the_portable_function() {
    check_host_function("AVX2", x86::avx2::compress);
}

/// The AVX2 function takes separate paths for a single block, the first pair,
/// later pairs and a last block without a partner. It is compared for every
/// count up to 40, each from its own state and unaligned offset, with random
/// bytes and with saturated ones.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_matches_the_portable_function_for_every_count_up_to_40() {
    const LENGTH: usize = BLOCK * 41 + 64;
    let random = random_bytes(LENGTH);
    for count in 0..=40 {
        let offset = 1 + count % 63;
        let saturated = vec![[0x00, 0x7f, 0x80, 0xff][count % 4]; LENGTH];
        let start: [u32; 8] =
            std::array::from_fn(|i| 0x9e37_79b9u32.wrapping_mul((count * 8 + i + 1) as u32));
        for data in [&random, &saturated] {
            let blocks = data[offset..offset + count * BLOCK].as_chunks::<BLOCK>().0;
            let mut actual = start;
            if !x86::avx2::compress(&mut actual, blocks) {
                assert_eq!(actual, start);
                eprintln!("AVX2 was not compared: this host lacks the instructions");
                return;
            }
            let mut expected = start;
            portable::compress(&mut expected, blocks);
            assert_eq!(actual, expected, "{count} blocks at offset {offset}");
        }
    }
}

/// Debuggers, profilers and Windows exception handling find the caller of a
/// function through its unwind entry. The compiler writes none for a naked
/// function, so the AVX2 kernel must describe itself.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_kernel_has_an_unwind_entry() {
    const OFFSET_IN_KERNEL: usize = 1024;
    let kernel = x86::avx2::kernel_address();
    let entry = function_with_unwind_entry(kernel.wrapping_byte_add(OFFSET_IN_KERNEL));
    assert_eq!(entry, kernel);
}

/// Start of the function whose unwind entry covers `address`, or null if there
/// is no entry.
#[cfg(all(target_arch = "x86_64", not(windows)))]
fn function_with_unwind_entry(address: *const c_void) -> *const c_void {
    // Part of the unwinder that the standard library links.
    unsafe extern "C" {
        fn _Unwind_FindEnclosingFunction(address: *const c_void) -> *const c_void;
    }
    // SAFETY: The function looks the address up in the unwind tables and does
    // not access the memory there.
    unsafe { _Unwind_FindEnclosingFunction(address) }
}

#[cfg(all(target_arch = "x86_64", windows))]
fn function_with_unwind_entry(address: *const c_void) -> *const c_void {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlLookupFunctionEntry(
            address: *const c_void,
            image: *mut *const c_void,
            history: *mut c_void,
        ) -> *const u32;
    }
    let mut image = std::ptr::null();
    // SAFETY: `image` is writable and the history table is optional. The
    // function looks the address up and does not access the memory there.
    let entry = unsafe { RtlLookupFunctionEntry(address, &mut image, std::ptr::null_mut()) };
    if entry.is_null() {
        return std::ptr::null();
    }
    // SAFETY: An entry lives as long as its image, and its first word is the
    // offset of the function from the start of the image.
    let offset = unsafe { *entry };
    image.wrapping_byte_add(offset as usize)
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_sha2_matches_the_portable_function() {
    check_host_function("AArch64 SHA2", aarch64::compress);
}

#[test]
fn hex_is_lowercase_and_zero_padded() {
    assert_eq!(hex([0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
}
