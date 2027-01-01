//! The interpreter against the CPU of the host.
//!
//! Comparisons of native code with the interpreter cannot find an error that both
//! have. Here the CPU of the host executes the vector instructions, those of SVE in
//! streaming mode. It needs FEAT_SME, so it is an Apple M4 or newer, which also has
//! FEAT_AFP and all extensions of Advanced SIMD except those for SM3 and SM4.

use std::arch::asm;
use std::collections::BTreeMap;

use super::encodings::{Side, setting};
use super::*;
use crate::aarch64::execute::math::FPCR_AH;
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};
use crate::aarch64::jit::words::is_scalable;
use rax_smir::runtime::executable_memory::ExecutableMemory;

/// QC and the exceptions in FPSR.
const FPSR_STATUS: u32 = 0x0800_009f;

/// Parts of the names of SVE instructions whose first 128 bits or whose flags depend on
/// the length of the vectors, although all segments of 128 bits hold the same values:
/// permutations, lengths, predicates for loops, and reductions.
const LENGTH_DEPENDENT: &[&str] = &[
    "uzp", "zip", "trn", "ext_", "splice", "tbl", "tbx", "rev_", "index", "dup_z.zi", "last",
    "compact", "sunpk", "uunpk", "punpk", "insr", "inc", "dec", "cnt", "addvl", "addpl", "rdvl",
    "addsvl", "addspl", "rdsvl", "while", "ptrue", "pnext", "brk", "addv", "maxv", "minv",
    "maxnmv", "minnmv", "andv", "orv", "fadda",
];
/// Instructions for which the host has the longer estimates of FEAT_RPRES with AH.
const ESTIMATES: &[&str] = &["recip_float", "sqrt_est_float", "frecpe", "frsqrte"];

/// The registers that an instruction can use. The vector registers and the predicates
/// repeat their values over the whole length.
struct Registers {
    vectors: Vec<u128>,
    predicates: Vec<u16>,
    general: [u64; 16],
    fpcr: u64,
    fpsr: u64,
    nzcv: u64,
}

impl Registers {
    /// Those of `cpu`, for vectors of `segments` times 128 bits.
    fn new(cpu: &AArch64Cpu, segments: usize) -> Self {
        let repeat = |value: u128| std::iter::repeat_n(value, segments);
        let vectors = cpu.v.iter().flat_map(|&value| repeat(value)).collect();
        let predicates = cpu.sve_p.iter().flat_map(|&value| repeat(value.into()));
        Self {
            vectors,
            predicates: predicates.map(|value| value as u16).collect(),
            general: std::array::from_fn(|index| cpu.get_x(index as u8)),
            fpcr: cpu.fpcr.into(),
            fpsr: cpu.fpsr.into(),
            nzcv: u64::from(cpu.nzcv) << 28,
        }
    }

    /// Names and values, without the repetitions.
    fn values(&self, segments: usize) -> Vec<(String, u128)> {
        let mut values = vec![
            ("NZCV".to_string(), (self.nzcv >> 28).into()),
            ("FPSR".to_string(), (self.fpsr as u32 & FPSR_STATUS).into()),
        ];
        let vectors = self.vectors.iter().step_by(segments).enumerate();
        values.extend(vectors.map(|(index, &value)| (format!("V{index}"), value)));
        let predicates = self.predicates.iter().step_by(segments).enumerate();
        values.extend(predicates.map(|(index, &value)| (format!("P{index}"), value.into())));
        let general = self.general.iter().enumerate();
        values.extend(general.map(|(index, &value)| (format!("X{index}"), value.into())));
        values
    }
}

fn host_has_streaming_mode() -> bool {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            old_length: *mut usize,
            new: *mut std::ffi::c_void,
            new_length: usize,
        ) -> std::ffi::c_int;
    }

    let mut value = 0i32;
    let mut length = size_of_val(&value);
    // SAFETY: The name is a C string. `value` has `length` bytes for the value, and
    // there is no new one.
    let status = unsafe {
        sysctlbyname(
            c"hw.optional.arm.FEAT_SME".as_ptr(),
            (&raw mut value).cast(),
            &raw mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0 && value == 1
}

/// The number of segments of 128 bits in a vector of streaming mode.
fn streaming_segments() -> usize {
    let bytes: usize;
    // SAFETY: `RDSVL X0, #1` only writes X0, and the caller knows that the host has it.
    unsafe {
        asm!(".inst 0x04bf5820", out("x0") bytes, options(nomem, nostack, preserves_flags));
    }
    bytes / 16
}

/// A function that loads the registers, executes `word` and stores them, in streaming
/// mode or outside of it. X20, X21 and X22 have the addresses of the vectors, the
/// predicates and the general registers, X23 to X25 have FPCR, FPSR and NZCV.
fn function(word: u32, streaming: bool) -> Vec<u8> {
    const SMSTART_SM: u32 = 0xd503_437f;
    const SMSTOP_SM: u32 = 0xd503_427f;
    const RET: u32 = 0xd65f_03c0;
    /// Bit 22 of `LDP` and `LDR Qt`, which `STP` and `STR` do not have.
    const LOAD: u32 = 1 << 22;
    /// `STR Zt` and `STR Pt` with these bits cleared are loads.
    const STORE: u32 = 0x6000_0000;
    let transfers = |loads: bool| {
        let load = if loads { LOAD } else { 0 };
        let store = if loads { 0 } else { STORE };
        let mut words = Vec::new();
        for register in 0..32 {
            // The field for the distance has two parts.
            let distance = (register >> 3) << 16 | (register & 7) << 10;
            if streaming {
                words.push(0x8580_4280 | store | distance | register); // ldr z, [x20, #n, mul vl]
                if register < 16 {
                    words.push(0x8580_02a0 | store | distance | register); // ldr p, [x21, ...]
                }
            } else {
                words.push(0x3d80_0280 | load | register << 10 | register); // str q, [x20, #16n]
            }
        }
        for pair in 0..8 {
            let registers = (2 * pair + 1) << 10 | 2 * pair;
            words.push(0xa900_02c0 | load | (2 * pair) << 15 | registers); // stp x, x, [x22, ...]
        }
        words
    };
    let mut words = Vec::new();
    words.extend(streaming.then_some(SMSTART_SM));
    words.extend(transfers(true));
    words.extend([
        0xd51b_4417, // msr fpcr, x23
        0xd51b_4438, // msr fpsr, x24
        0xd51b_4219, // msr nzcv, x25
        word,
        0xd53b_4438, // mrs x24, fpsr
        0xd53b_4219, // mrs x25, nzcv
    ]);
    words.extend(transfers(false));
    words.extend(streaming.then_some(SMSTOP_SM));
    words.push(RET);
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Execute `word`, which accesses no memory and only registers in `registers`.
fn execute(word: u32, streaming: bool, registers: &mut Registers) {
    let code = ExecutableMemory::new(&function(word, streaming)).unwrap();
    // SAFETY: `code` is a complete function. It accesses the three arrays, which have
    // all registers for the length of the vectors, and no other memory. The block names
    // everything that it changes, and has the old FPCR at its end. The mode is the old
    // one too, because the function leaves streaming mode if it enters it.
    unsafe {
        asm!(
            "mrs x26, fpcr",
            "blr {code}",
            "msr fpcr, x26",
            code = in(reg) code.as_ptr(),
            in("x20") registers.vectors.as_mut_ptr(),
            in("x21") registers.predicates.as_mut_ptr(),
            in("x22") registers.general.as_mut_ptr(),
            in("x23") registers.fpcr,
            inout("x24") registers.fpsr,
            inout("x25") registers.nzcv,
            out("x26") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _,
            out("p4") _, out("p5") _, out("p6") _, out("p7") _,
            out("p8") _, out("p9") _, out("p10") _, out("p11") _,
            out("p12") _, out("p13") _, out("p14") _, out("p15") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("ffr") _,
            clobber_abi("C"),
        );
    }
}

/// A word of `encoding` that names none of the general registers from X16 on, if that
/// is possible.
fn restricted_word(encoding: &Encoding, random: &mut Random) -> u32 {
    let word = encoding.word(random);
    // The upper bits of the fields for Rd, Rn, and Rm of some SVE instructions.
    [4, 9, 20].into_iter().fold(word, |word, bit| {
        let changed = word & !(1 << bit);
        let has_general = bit != 20 || is_scalable(word) && word >> 26 & 7 == 1;
        if has_general && encoding.matches(changed) {
            changed
        } else {
            word
        }
    })
}

fn has_part(encoding: &Encoding, parts: &[&str]) -> bool {
    let name = encoding.name.to_lowercase();
    parts.iter().any(|part| name.contains(part))
}

/// Whether the host executes the vector instructions of `encoding`, and gives the first
/// 128 bits that they have for vectors of this length.
fn is_comparable(encoding: &Encoding, streaming: bool) -> bool {
    if is_scalable(encoding.word(&mut Random(0))) {
        streaming && !has_part(encoding, LENGTH_DEPENDENT)
    } else {
        !has_part(encoding, &["sm3", "sm4"])
    }
}

/// Whether `word` is a vector instruction that accesses no memory.
fn processes_vectors(word: u32) -> bool {
    if is_scalable(word) {
        word >> 31 == 0
    } else {
        word >> 25 & 7 == 7
    }
}

#[test]
fn the_interpreter_matches_the_cpu_of_the_host() {
    if !host_has_streaming_mode() {
        return;
    }
    let segments = streaming_segments();
    let words = setting("RAX_A64_JIT_SWEEP_WORDS", 12);
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0x4ea1));
    let mut side = Side::with_every_extension(SCTLR_M, false);
    // The host has none of the optional extensions of SVE2.
    side.cpu.config.features = ArmFeatures::armv9_2_base()
        | ArmFeatures::CRYPTO_AES
        | ArmFeatures::CRYPTO_SHA1
        | ArmFeatures::CRYPTO_SHA256
        | ArmFeatures::CRYPTO_SHA512
        | ArmFeatures::CRYPTO_SHA3;
    side.cpu.enable_alternate_fp();
    let mut failures = BTreeMap::new();
    let mut compared = 0;
    for (number, encoding) in a64_encodings().iter().enumerate() {
        for streaming in [false, true] {
            if !is_comparable(encoding, streaming) {
                continue;
            }
            for _ in 0..words {
                let word = restricted_word(encoding, random);
                if !processes_vectors(word) {
                    continue;
                }
                side.prepare(word, 1, random.next());
                let cpu = &mut side.cpu;
                cpu.restore_streaming_state(streaming.into(), [0; 16]);
                cpu.fpcr = cpu.fpcr & !7 | random.below(8) as u32;
                if has_part(encoding, ESTIMATES) {
                    cpu.fpcr &= !FPCR_AH;
                }
                let segments = if streaming { segments } else { 1 };
                let mut host = Registers::new(cpu, segments);
                let before = host.values(segments);
                let fpcr = cpu.fpcr;
                cpu.step_system().unwrap();
                if took_exception(cpu) {
                    continue;
                }
                execute(word, streaming, &mut host);
                compared += 1;
                let interpreter = Registers::new(cpu, segments).values(segments);
                let differences: Vec<_> = interpreter
                    .into_iter()
                    .zip(host.values(segments))
                    .filter(|(interpreter, host)| interpreter != host)
                    .map(|((name, interpreter), (_, host))| {
                        format!("{name} {interpreter:#x} instead of {host:#x}")
                    })
                    .collect();
                if !differences.is_empty() {
                    failures.entry((number, streaming)).or_insert_with(|| {
                        format!(
                            "{}, {word:#010x}, FPCR {fpcr:#x}, streaming {streaming}: {}\n{before:x?}",
                            encoding.name,
                            differences.join(", ")
                        )
                    });
                }
            }
        }
    }
    let failures: Vec<_> = failures.into_values().collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let expected = 600 * words;
    assert!(compared > expected, "only {compared} comparisons");
}
