//! Programs that hash a block with the instructions of SHA-1 and SHA-256. Their
//! results are the digests of the examples for FIPS 180-4, which neither the
//! interpreter nor a lowerer has computed.
//!
//! Which of the two lowerings for x86-64 hosts runs depends on the SHA extensions
//! of the host. `RAX_JIT_HOST_BASELINE` selects the one without them.

use super::encodings::{every_extension, permit_vectors};
use super::*;

/// The block of the message "abc".
const BLOCK: [u32; 16] = [0x61626380, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24];

const SHA256_CONSTANTS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
const SHA256_START: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const SHA256_DIGEST: [u32; 8] = [
    0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad,
];

const SHA1_CONSTANTS: [u32; 4] = [0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6];
const SHA1_START: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
const SHA1_DIGEST: [u32; 5] = [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d];

/// Registers of the four quadwords of the schedule, and of the constants.
const SCHEDULE: u32 = 4;
const CONSTANTS: u32 = 16;

const ADD_4S: u32 = 0x4ea0_8400;
const ORR_16B: u32 = 0x4ea0_1c00;

fn three_registers(opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    opcode | rm << 16 | rn << 5 | rd
}

fn two_registers(opcode: u32, rd: u32, rn: u32) -> u32 {
    opcode | rn << 5 | rd
}

/// The register of the scheduled words of four rounds, `distance` steps ahead.
fn schedule(step: u32, distance: u32) -> u32 {
    SCHEDULE + (step + distance) % 4
}

/// V0 and V1 have the state.
fn sha256_program() -> Vec<u32> {
    const SCHEDULED: u32 = 2;
    const SAVED: u32 = 3;
    let mut program = Vec::new();
    for step in 0..16 {
        let words = schedule(step, 0);
        program.extend([
            three_registers(ADD_4S, SCHEDULED, words, CONSTANTS + step),
            three_registers(ORR_16B, SAVED, 0, 0),
            three_registers(0x5e00_4000, 0, 1, SCHEDULED), // sha256h
            three_registers(0x5e00_5000, 1, SAVED, SCHEDULED), // sha256h2
        ]);
        if step < 12 {
            let [next, third, last] = [1, 2, 3].map(|distance| schedule(step, distance));
            program.extend([
                two_registers(0x5e28_2800, words, next),          // sha256su0
                three_registers(0x5e00_6000, words, third, last), // sha256su1
            ]);
        }
    }
    program
}

/// V0 has A to D, and V1 has E.
fn sha1_program() -> Vec<u32> {
    // sha1c, sha1p, sha1m, sha1p
    const ROUNDS: [u32; 4] = [0x5e00_0000, 0x5e00_1000, 0x5e00_2000, 0x5e00_1000];
    let mut program = Vec::new();
    for step in 0..20 {
        let words = schedule(step, 0);
        let phase = step / 5;
        program.extend([
            three_registers(ADD_4S, 2, words, CONSTANTS + phase),
            two_registers(0x5e28_0800, 3, 0), // sha1h
            three_registers(ROUNDS[phase as usize], 0, 1, 2),
            three_registers(ORR_16B, 1, 3, 3),
        ]);
        if step < 16 {
            let [next, third, last] = [1, 2, 3].map(|distance| schedule(step, distance));
            program.extend([
                three_registers(0x5e00_3000, words, next, third), // sha1su0
                two_registers(0x5e28_1800, words, last),          // sha1su1
            ]);
        }
    }
    program
}

fn vector(words: &[u32]) -> u128 {
    let words = words.iter().rev();
    words.fold(0, |vector, &word| vector << 32 | u128::from(word))
}

/// The state after `program` has added the rounds for [`BLOCK`] to `start`.
fn digest(context: &str, program: &[u32], start: &[u32], constants: &[u128]) -> Vec<u32> {
    let setup = Setup {
        features: every_extension(),
        ..Setup::at(1)
    };
    let cpu = compare(context, setup, program, |cpu| {
        permit_vectors(cpu);
        for (register, words) in start.chunks(4).enumerate() {
            cpu.v[register] = vector(words);
        }
        for (register, words) in BLOCK.chunks(4).enumerate() {
            cpu.v[SCHEDULE as usize + register] = vector(words);
        }
        cpu.v[CONSTANTS as usize..][..constants.len()].copy_from_slice(constants);
    });
    assert_ne!(native_instructions(&cpu), 0, "{context}");
    let stats = cpu.jit.stats.as_ref().unwrap();
    if cfg!(target_arch = "x86_64") {
        assert_eq!(stats.helped_instructions, 0, "{context}");
    }
    start
        .iter()
        .enumerate()
        .map(|(index, word)| {
            let state = cpu.v[index / 4] >> (32 * (index % 4));
            word.wrapping_add(state as u32)
        })
        .collect()
}

#[test]
fn sha256_of_a_block_is_the_published_one() {
    let constants: Vec<u128> = SHA256_CONSTANTS.chunks(4).map(vector).collect();
    let result = digest("SHA-256", &sha256_program(), &SHA256_START, &constants);
    assert_eq!(result, SHA256_DIGEST);
}

#[test]
fn sha1_of_a_block_is_the_published_one() {
    let constants = SHA1_CONSTANTS.map(|constant| vector(&[constant; 4]));
    let result = digest("SHA-1", &sha1_program(), &SHA1_START, &constants);
    assert_eq!(result, SHA1_DIGEST);
}
