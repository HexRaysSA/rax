//! Native code on a memory whose data is big-endian. No page of it has a host
//! pointer, so every access calls the CPU.

use super::alignment::TIERS;
use super::encodings::{Side, difference};
use super::*;
use crate::aarch64::jit::tests::walker::{Random, a64_encodings};
use rax_model_arm::common::memory::StandardMemory;

/// The tables of all translation levels.
const TABLES: std::ops::Range<u64> = 0x1_0000..LEVEL3_TABLE + 0x1000;

/// Give `cpu` a big-endian memory with the same bytes. Only the descriptors of
/// the translation tables follow the byte order.
fn reverse_byte_order(cpu: &mut AArch64Cpu) {
    let mut bytes = vec![0; RAM_BYTES];
    cpu.memory.read(0, &mut bytes).unwrap();
    let tables = TABLES.start as usize..TABLES.end as usize;
    for descriptor in bytes[tables].chunks_exact_mut(8) {
        descriptor.reverse();
    }
    let mut memory = StandardMemory::with_ram(0, RAM_BYTES);
    memory.set_require_alignment(false);
    memory.set_big_endian(true);
    memory.write(0, &bytes).unwrap();
    cpu.memory = Box::new(memory);
}

fn put_code(cpu: &mut AArch64Cpu, words: [u32; 2]) {
    let bytes = words.map(u32::to_le_bytes).concat();
    cpu.memory.write(PHYSICAL + CODE, &bytes).unwrap();
    cpu.clear_jit_cache();
}

/// Whether the word is in the encoding group of loads and stores.
fn is_access(word: u32) -> bool {
    word >> 25 & 0b0101 == 0b0100
}

#[test]
fn accesses_to_a_big_endian_memory_match_the_interpreter() {
    const WORDS_PER_ENCODING: usize = 40;
    let mut sides = [true, false].map(|jit| {
        // The tier for single instructions has no accesses while SP is checked.
        let mut side = Side::with_every_extension(SCTLR_M, jit);
        reverse_byte_order(&mut side.cpu);
        side
    });
    let registers = sides[0].cpu.sysregs.clone();
    let mut random = Random(0xbe);
    let mut failures = Vec::new();
    for (tier, run_native) in TIERS {
        let mut ran = 0;
        for encoding in a64_encodings() {
            for _ in 0..WORDS_PER_ENCODING {
                let word = encoding.word(&mut random);
                if !is_access(word) {
                    continue;
                }
                let seed = random.next();
                let el = random.below(2) as u8;
                // Half of the comparisons of `CAS` and `CASP` succeed.
                let compares_equal = random.below(2) == 0;
                for side in &mut sides {
                    side.cpu.sysregs = registers.clone();
                    side.prepare(word, el, seed);
                    side.cpu.fpcr = 0;
                    put_code(&mut side.cpu, [word, ADD_X0_1]);
                    if compares_equal {
                        expect_memory(side, word);
                    }
                }
                let [native, direct] = &mut sides;
                let attempts = run_native(&mut native.cpu);
                for _ in 0..attempts {
                    direct.cpu.step_system().unwrap();
                }
                ran += attempts.min(1);
                if let Some(difference) = difference(native, direct) {
                    failures.push(format!(
                        "{tier}, {} {word:#010x} at EL{el}, seed {seed:#x}: {difference}",
                        encoding.name
                    ));
                }
            }
        }
        println!("{tier}: {ran} words");
        // A region returns to the interpreter for each of these accesses.
        let expected = if tier == "region" { 0 } else { 1000 };
        assert!(ran >= expected, "{tier}: only {ran} words");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Put what the interpreter reads for `CAS` and `CASP` into their comparison
/// registers.
fn expect_memory(side: &mut Side, word: u32) {
    let is_pair = word & 0xbfa0_7c00 == 0x0820_7c00;
    let is_single = word & 0x3fa0_7c00 == 0x08a0_7c00;
    if !is_pair && !is_single {
        return;
    }
    let cpu = &mut side.cpu;
    let size = if is_pair {
        2 + (word >> 30 & 1)
    } else {
        word >> 30
    };
    let element = 1_u64 << size;
    let base = match word >> 5 & 31 {
        31 => cpu.current_sp(),
        register => cpu.get_x(register as u8),
    };
    let first = (word >> 16 & 31) as u8;
    for index in 0..=u8::from(is_pair) {
        let address = base.wrapping_add(element * u64::from(index));
        let mut bytes = [0; 8];
        let offset = 8 - element as usize;
        let is_data = (USER_DATA..VECTORS - 8).contains(&address);
        if is_data && first + index < 31 {
            cpu.memory
                .read(PHYSICAL + address, &mut bytes[offset..])
                .unwrap();
            cpu.set_x(first + index, u64::from_be_bytes(bytes));
        }
    }
}
