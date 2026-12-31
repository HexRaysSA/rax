//! How a region executes each form of each instruction.
//!
//! The encodings are all 16-bit ones, for each value of the opcode fields of a
//! 32-bit one a fixed-seed sample of the other bits, and words of the forms
//! that such a sample can miss. A form is a mnemonic with its instruction set
//! and, where the class depends on it, a variant such as a transfer of the
//! User mode registers. Forms that the interpreter treats as undefined are
//! counted separately. They have to be of the class `helper`: the owner of the
//! CPU takes the exception in a step without a fetch and a decoder, and native
//! code goes on in the handler. The class of a form is the worst class of its
//! encodings:
//! - `native`: native code. A slow path may call the runtime.
//! - `helper`: native code that always calls a helper.
//! - `callout`: the interpreter runs the instruction and the region goes on.
//! - `exit`: the region ends at the instruction.
//! - `reject`: a region with this instruction does not compile.
//!
//! The interpreter defines a behavior for most UNPREDICTABLE encodings, and
//! regions have a helper for many of them. They do not count towards the class
//! of a form that also has other encodings, and have counts of their own; see
//! [`is_unpredictable`].
//!
//! The tests compare the class of every form with the lists in this file.
//! `RAX_A32_CENSUS=1` prints every form that is not native, and
//! `RAX_A32_CENSUS=all` the native ones as well.

use std::collections::BTreeMap;

use super::differential::{Random, check, interpret};
use super::env::{CODE, RAM_BASE, TestEnv};
use super::vector::thumb_vector;
use crate::aarch32::cpu::{ProcessorMode, Psr};
use crate::aarch32::jit::cache::Start;
use crate::aarch32::jit::config::region_config;
use crate::aarch32::jit::discover::{KnownCode, discover};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic, ThumbDecoder};
use rax_smir::lower::cross::arm::aarch32::region::{self, op::Op};

/// Sampled values of the other bits per value of the opcode fields.
const SAMPLES: u32 = 8;
const SEED: u64 = 0xa32_ce45;

/// Encodings of which one field or more has a fixed value that the samples
/// rarely have. The words are from `llvm-mc`.
const SPARSE_A32: &[u32] = &[
    0xf57f_f01f, // clrex
    0xf57f_f04f, // dsb sy
    0xf57f_f05b, // dmb ish
    0xf57f_f06f, // isb sy
    0xf57f_f070, // sb
    0xf102_0013, // cps #19
    0xf10c_0080, // cpsid i
    0xf10a_01d2, // cpsie aif, #18
    0xf101_0200, // setend be
    0xe160_006e, // eret
    0xe140_0071, // hvc #1
    0xe160_0071, // smc #1
    0xe320_f000, // nop
    0xe320_f001, // yield
    0xe320_f002, // wfe
    0xe320_f003, // wfi
    0xe320_f004, // sev
    0xe320_f005, // sevl
    0xe320_f0f1, // dbg #1
    0xe320_f014, // csdb
    0xe320_f010, // esb
    0xe10f_0000, // mrs r0, apsr
    0xe14f_0000, // mrs r0, spsr
    0xe100_0200, // mrs r0, r8_usr
    0xe120_f200, // msr r8_usr, r0
    0xe12f_f000, // msr cpsr_fsxc, r0
    0xe12f_ff20, // bxj r0
    0xf8b0_0a00, // rfeia r0!
    0xf8ed_0513, // srsia sp!, #19
    0xeef1_0a10, // vmrs r0, fpscr
    0xeef7_0a10, // vmrs r0, mvfr0
    0xeef8_0a10, // vmrs r0, fpexc
    0xeee1_0a10, // vmsr fpscr, r0
    0xeee8_0a10, // vmsr fpexc, r0
    0xee00_0910, // vmov.f16 s0, r0
    0xee10_0910, // vmov.f16 r0, s0
    0xec51_0b12, // vmov r0, r1, d2
    0xec41_0b12, // vmov d2, r0, r1
    0xed2d_2b04, // vpush {d2, d3}
    0xecbd_2b04, // vpop {d2, d3}
    0xed2d_1a02, // vpush {s2, s3}
    0xecbd_1a02, // vpop {s2, s3}
    0xfc02_0c44, // vmmla.bf16 q0, q1, q2
    0xe191_0c9f, // lda r0, [r1]
    0xe1d1_0c9f, // ldab r0, [r1]
    0xe1f1_0c9f, // ldah r0, [r1]
    0xe191_0e9f, // ldaex r0, [r1]
    0xe1d1_0e9f, // ldaexb r0, [r1]
    0xe1f1_0e9f, // ldaexh r0, [r1]
    0xe1b1_2e9f, // ldaexd r2, r3, [r1]
    0xe181_fc90, // stl r0, [r1]
    0xe1c1_fc90, // stlb r0, [r1]
    0xe1e1_fc90, // stlh r0, [r1]
    0xe181_4e90, // stlex r4, r0, [r1]
    0xe1c1_4e90, // stlexb r4, r0, [r1]
    0xe1e1_4e90, // stlexh r4, r0, [r1]
    0xe1a1_4e92, // stlexd r4, r2, r3, [r1]
    0xe191_0f9f, // ldrex r0, [r1]
    0xe1d1_0f9f, // ldrexb r0, [r1]
    0xe1f1_0f9f, // ldrexh r0, [r1]
    0xe1b1_2f9f, // ldrexd r2, r3, [r1]
    0xe181_4f90, // strex r4, r0, [r1]
    0xe1c1_4f90, // strexb r4, r0, [r1]
    0xe1e1_4f90, // strexh r4, r0, [r1]
    0xe1a1_4f92, // strexd r4, r2, r3, [r1]
    0xe7cb_021f, // bfc r0, #4, #8
    0xe710_f211, // sdiv r0, r1, r2
    0xe730_f211, // udiv r0, r1, r2
    0xe101_0042, // crc32b r0, r1, r2
    0xe141_0242, // crc32cw r0, r1, r2
    0xf5d0_f000, // pld [r0]
    0xf590_f000, // pldw [r0]
    0xf4d0_f000, // pli [r0]
    0xee10_0f10, // mrc p15, 0, r0, c0, c0, 0
    0xee07_0fba, // mcr p15, 0, r0, c7, c10, 5
    0xee07_0f90, // mcr p15, 0, r0, c7, c0, 4
    0xee10_0e10, // mrc p14, 0, r0, c0, c0, 0
    0xee01_0e10, // mcr p14, 0, r0, c1, c0, 0
    0xeef2_0e10, // mrc p14, 7, r0, c2, c0, 0
    0xec51_0f02, // mrrc p15, 0, r0, r1, c2
    0xec51_0f1e, // mrrc p15, 1, r0, r1, c14
    0xec41_0f02, // mcrr p15, 0, r0, r1, c2
    0xed90_5e00, // ldc p14, c5, [r0]
    0xed80_5e00, // stc p14, c5, [r0]
    0xee20_1012, // mia acc0, r2, r1
    0xee28_1012, // miaph acc0, r2, r1
    0xee2c_1012, // miabb acc0, r2, r1
    0xee2d_1012, // miabt acc0, r2, r1
    0xee2e_1012, // miatb acc0, r2, r1
    0xee2f_1012, // miatt acc0, r2, r1
    0xee20_1132, // tmia wr9, r2, r1
    0xec41_0000, // mar acc0, r0, r1
    0xec51_0000, // mra r0, r1, acc0
    0xec41_0001, // tmcrr wr1, r0, r1
    0xec51_0001, // tmrrc r0, r1, wr1
    0xee01_0110, // tmcr wcon, r0
    0xee11_0110, // tmrc r0, wcon
    0xee00_0111, // wmacu wr0, wr0, wr1
    0xed90_1000, // wldrb wr1, [r0]
    0xedd0_1100, // wldrd wr1, [r0]
    0xed80_1000, // wstrb wr1, [r0]
    0xedc0_1100, // wstrd wr1, [r0]
    0xfd90_8100, // wldrw wcgr0, [r0]
    0xfd80_8100, // wstrw wcgr0, [r0]
    0xee1f_0f11, // mrc p15, 0, r0, c15, c1, 0
    0xee0f_0f11, // mcr p15, 0, r0, c15, c1, 0
];
/// The same for 32-bit Thumb instructions.
const SPARSE_T32: &[u32] = &[
    0xf3bf_8f2f, // clrex
    0xf3bf_8f4f, // dsb sy
    0xf3bf_8f5b, // dmb ish
    0xf3bf_8f6f, // isb sy
    0xf3bf_8f70, // sb
    0xf3af_8113, // cps #19
    0xf3af_85f2, // cpsie aif, #18
    0xf3de_8f00, // eret
    0xf3de_8f04, // subs pc, lr, #4
    0xf7e0_8001, // hvc.w #1
    0xf7f1_8000, // smc #1
    0xf3af_8000, // nop.w
    0xf3af_8001, // yield.w
    0xf3af_8002, // wfe.w
    0xf3af_8003, // wfi.w
    0xf3af_8004, // sev.w
    0xf3af_8005, // sevl.w
    0xf3af_80f1, // dbg #1
    0xf3af_8014, // csdb
    0xfa01_f002, // lsl.w r0, r1, r2
    0xf3af_8010, // esb.w
    0xf3ef_8000, // mrs r0, apsr
    0xf3ff_8000, // mrs r0, spsr
    0xf3e0_8020, // mrs r0, r8_usr
    0xf380_8020, // msr r8_usr, r0
    0xf380_8f00, // msr cpsr_fsxc, r0
    0xf3c0_8f00, // bxj r0
    0xe92d_41f0, // push.w {r4-r8, lr}
    0xe8bd_41f0, // pop.w {r4-r8, lr}
    0xe8bd_81f0, // pop.w {r4-r8, pc}
    0xe9b0_c000, // rfeia r0!
    0xe9ad_c013, // srsia sp!, #19
    0xeef1_0a10, // vmrs r0, fpscr
    0xeef7_0a10, // vmrs r0, mvfr0
    0xeef8_0a10, // vmrs r0, fpexc
    0xeee1_0a10, // vmsr fpscr, r0
    0xeee8_0a10, // vmsr fpexc, r0
    0xee00_0910, // vmov.f16 s0, r0
    0xee10_0910, // vmov.f16 r0, s0
    0xec51_0b12, // vmov r0, r1, d2
    0xec41_0b12, // vmov d2, r0, r1
    0xed2d_2b04, // vpush {d2, d3}
    0xecbd_2b04, // vpop {d2, d3}
    0xed2d_1a02, // vpush {s2, s3}
    0xecbd_1a02, // vpop {s2, s3}
    0xfc02_0c44, // vmmla.bf16 q0, q1, q2
    0xfca2_0c44, // vusmmla.s8 q0, q1, q2
    0xefa2_0e04, // vmull.p64 q0, d2, d4
    0xe8d1_0faf, // lda r0, [r1]
    0xe8d1_0fcf, // ldaexb r0, [r1]
    0xe8d1_0fdf, // ldaexh r0, [r1]
    0xe8d1_23ff, // ldaexd r2, r3, [r1]
    0xe8c1_0faf, // stl r0, [r1]
    0xe8c1_0fc4, // stlexb r4, r0, [r1]
    0xe8c1_0fd4, // stlexh r4, r0, [r1]
    0xe8c1_23f4, // stlexd r4, r2, r3, [r1]
    0xe8d1_0f4f, // ldrexb r0, [r1]
    0xe8d1_0f5f, // ldrexh r0, [r1]
    0xe8d1_237f, // ldrexd r2, r3, [r1]
    0xe8c1_0f44, // strexb r4, r0, [r1]
    0xe8c1_0f54, // strexh r4, r0, [r1]
    0xe8c1_2374, // strexd r4, r2, r3, [r1]
    0xf36f_100b, // bfc r0, #4, #8
    0xfb01_f002, // mul r0, r1, r2
    0xfa4f_f081, // sxtb.w r0, r1
    0xfa0f_f081, // sxth.w r0, r1
    0xfa2f_f081, // sxtb16 r0, r1
    0xfa5f_f081, // uxtb.w r0, r1
    0xfa1f_f081, // uxth.w r0, r1
    0xfa3f_f081, // uxtb16 r0, r1
    0xfac1_f082, // crc32b r0, r1, r2
    0xfad1_f0a2, // crc32cw r0, r1, r2
    0xf890_f000, // pld [r0]
    0xf8b0_f000, // pldw [r0]
    0xf990_f000, // pli [r0]
    0xee10_0f10, // mrc p15, 0, r0, c0, c0, 0
    0xee07_0fba, // mcr p15, 0, r0, c7, c10, 5
    0xee07_0f90, // mcr p15, 0, r0, c7, c0, 4
    0xee10_0e10, // mrc p14, 0, r0, c0, c0, 0
    0xee01_0e10, // mcr p14, 0, r0, c1, c0, 0
    0xeef2_0e10, // mrc p14, 7, r0, c2, c0, 0
    0xec51_0f02, // mrrc p15, 0, r0, r1, c2
    0xec51_0f1e, // mrrc p15, 1, r0, r1, c14
    0xec41_0f02, // mcrr p15, 0, r0, r1, c2
    0xed90_5e00, // ldc p14, c5, [r0]
    0xed80_5e00, // stc p14, c5, [r0]
];

/// The A32 encodings of all VFP operations with one operand, all Advanced
/// SIMD operations with two registers of the miscellaneous class and the
/// SHA operations with three registers. Their opcodes are in fields that the
/// samples fill at random.
fn sparse_vector_words(random: &mut Random) -> Vec<u32> {
    let mut words = Vec::new();
    let mut add = |opcode: u32| {
        for _ in 0..2 {
            // Registers with even numbers, which can name quadwords.
            words.push(opcode | random.word() & 0x0040_e02e);
        }
    };
    for opcode in 0..0x10u32 {
        for precision in 1..=3u32 {
            for operation in 0..2u32 {
                let fields = opcode << 16 | precision << 8 | operation << 7;
                add(0xeeb0_0840 | fields);
                add(0xfeb0_0840 | fields);
            }
        }
    }
    for fields in 0..0x200u32 {
        add(0xf3b0_0000 | fields >> 5 << 16 | (fields & 0x1f) << 6);
    }
    for operation in 0..8u32 {
        add(0xf200_0c40 | operation >> 2 << 24 | (operation & 3) << 20);
    }
    words
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Native,
    Helper,
    Callout,
    Exit,
    Reject,
}

impl Class {
    const ALL: [Self; 5] = [
        Self::Native,
        Self::Helper,
        Self::Callout,
        Self::Exit,
        Self::Reject,
    ];
}

/// The forms that the interpreter runs within a region.
const CALLOUTS: &[(&str, &str)] = &[];
/// The forms at which a region ends.
const EXITS: &[(&str, &str)] = &[
    ("MCR that waits for an interrupt", "waits for an interrupt"),
    ("WFI", "waits for an interrupt"),
];
/// Suffix of the data-processing and LDM forms that restore the CPSR.
const EXCEPTION_RETURN: &str = " exception return";
/// The number of the FPSCR in VMRS and VMSR.
const FPSCR: u32 = 1;
/// The forms that call a helper.
const HELPERS: &[(&str, &str)] = &[
    ("BKPT", "takes a breakpoint exception"),
    ("CDP of Wireless MMX", "calculates in a coprocessor"),
    ("CDP2 of Wireless MMX", "calculates in a coprocessor"),
    ("ERET", "returns from an exception"),
    ("HVC", "takes an exception to Hyp mode"),
    ("LDC of Wireless MMX", "loads a register of a coprocessor"),
    ("MCR of Wireless MMX", "writes a register of a coprocessor"),
    ("MCR of a control register", "decides how code executes"),
    ("MCR of a debug register", "sends a word to a debugger"),
    ("MCR of the TLB", "ends translations"),
    ("MCRR", "writes a system register"),
    ("MRC of Wireless MMX", "reads a register of a coprocessor"),
    (
        "MRC of a control register",
        "has a value that depends on others",
    ),
    ("MRC of a debug register", "takes a word from a debugger"),
    ("MRRC", "reads a system register"),
    (
        "POP of User registers",
        "is an UNPREDICTABLE LDM with writeback",
    ),
    (
        "PUSH of User registers",
        "is an UNPREDICTABLE STM with writeback",
    ),
    ("RFE", "returns from an exception"),
    ("SEV", "signals an event to other CPUs"),
    ("SEVL", "sets the event register"),
    ("SRS", "stores to the stack of another mode"),
    ("STC of Wireless MMX", "stores a register of a coprocessor"),
    ("SVC", "takes a supervisor call exception"),
    ("VJCVT.S32.F64", "converts modulo 2^32"),
    ("WFE", "takes an event, or waits for one"),
    (
        "data processing with RRX of the PC",
        "is an unusual operand",
    ),
];
/// Suffix of the LDM and STM forms that transfer User mode registers.
const USER_REGISTERS: &str = " of User registers";

/// The worst class of the encodings of a form, with one encoding.
type Form = (Class, u32);

#[derive(Default)]
struct Census {
    forms: BTreeMap<String, Form>,
    /// Classes of the UNPREDICTABLE encodings.
    unpredictable: BTreeMap<String, Form>,
    /// Classes of the encodings that the interpreter treats as undefined.
    undefined: BTreeMap<String, Form>,
}

/// CPUs that together implement every instruction, in a mode that may
/// execute them.
fn cpus() -> Vec<TestEnv> {
    let profiles = [
        Aarch32CoreProfile::cortex_a32_v8a32(),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V7A),
    ];
    profiles.into_iter().map(privileged).collect()
}

/// A CPU in Supervisor mode with addresses of RAM in all registers.
fn privileged(profile: Aarch32CoreProfile) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    env.takes_exceptions = true;
    if profile.isa == Aarch32Isa::V8A32 {
        env.enable_extensions();
    }
    if profile.has_xscale_acc0() {
        env.cpu.xscale.cpar = 3;
    }
    env.cpu.change_mode(ProcessorMode::Supervisor);
    env.cpu.cpsr.mode = ProcessorMode::Supervisor as u8;
    for register in 0..15 {
        env.cpu.regs[register] = RAM_BASE + 0x3000;
    }
    env
}

/// The variant of a form whose class differs from that of the plain one.
fn variant(insn: &DecodedInsn, op: &Op, profile: Aarch32CoreProfile) -> &'static str {
    let raw = insn.raw;
    let thumb = insn.state.is_thumb();
    let is_conditional = raw >> 28 != 15;
    if !thumb && is_conditional && raw >> 25 & 7 == 0b100 && raw >> 22 & 1 != 0 {
        let returns = raw >> 20 & 1 != 0 && raw >> 15 & 1 != 0;
        return if returns {
            EXCEPTION_RETURN
        } else {
            USER_REGISTERS
        };
    }
    let moves_accumulator = matches!(
        op,
        Op::Accumulate { .. } | Op::ReadAccumulator { .. } | Op::WriteAccumulator { .. }
    );
    if moves_accumulator {
        return " of an accumulator";
    }
    let saved_status_bit = if thumb { 20 } else { 22 };
    match insn.mnemonic {
        Mnemonic::CDP
        | Mnemonic::CDP2
        | Mnemonic::LDC
        | Mnemonic::STC
        | Mnemonic::MCR
        | Mnemonic::MRC
        | Mnemonic::MCRR
        | Mnemonic::MRRC
            if raw >> 8 & 15 < 2 && profile.has_xscale_acc0() =>
        {
            " of Wireless MMX"
        }
        Mnemonic::WFE | Mnemonic::WFI | Mnemonic::SEV | Mnemonic::SEVL if *op == Op::Nop => {
            " before ARMv6"
        }
        Mnemonic::MRS | Mnemonic::MSR if raw >> saved_status_bit & 1 != 0 => " SPSR",
        Mnemonic::VMRS | Mnemonic::VMSR if raw >> 16 & 15 != FPSCR => " of a system register",
        Mnemonic::MCR if raw & 0x00ef_0fff == 0x0007_0f90 => " that waits for an interrupt",
        // CP14 without Jazelle has no registers.
        Mnemonic::MCR | Mnemonic::MRC if raw >> 8 & 15 == 14 && profile.has_jazelle_dbx() => {
            " of a debug register"
        }
        Mnemonic::MCR | Mnemonic::MRC if raw >> 8 & 15 == 15 => {
            cp15_variant(insn, profile.is_pre_v6())
        }
        Mnemonic::B
        | Mnemonic::BL
        | Mnemonic::BX
        | Mnemonic::BLX
        | Mnemonic::CBZ
        | Mnemonic::CBNZ
        | Mnemonic::TBB
        | Mnemonic::TBH => "",
        _ if is_data_processing_return(insn) => EXCEPTION_RETURN,
        _ if op.is_control() && !op.is_served() => " to PC",
        _ => "",
    }
}

/// The variant of a transfer of CP15 that the runtime executes: maintenance of
/// the TLB, or a register that decides how code executes or whose value depends
/// on others.
fn cp15_variant(insn: &DecodedInsn, is_pre_v6: bool) -> &'static str {
    let field = |lsb: u32, mask: u32| insn.raw >> lsb & mask;
    let register = (field(16, 15), field(21, 7), field(0, 15), field(5, 7));
    let is_read = insn.mnemonic == Mnemonic::MRC;
    let is_control_register = match register {
        // TTBR0, DACR and CONTEXTIDR select an address space that the CPU may
        // have used before. The thread IDs change nothing.
        (2 | 3, 0, 0, 0) | (13, 0, 0, 1..=4) => false,
        (8 | 10, ..) if !is_read => return " of the TLB",
        (1 | 2 | 3 | 13, ..) if !is_read => true,
        (9 | 15, ..) if !is_read && is_pre_v6 => true,
        // PMCNTENSET and PMCNTENCLR.
        (9, 0, 12, 1 | 2) => !is_read,
        // CPACR and the registers of the Security Extensions.
        (1, 0, 0, 2) | (1, 0, 1, _) => true,
        // ID_ISAR5 and ID_ISAR6.
        (0, 0, 2, 5 | 7) => !is_pre_v6,
        // HCR, HCPTR, HSTR, HSCTLR, HVBAR and HSR.
        (1, 4, 1, 0 | 2 | 3) | (1 | 12, 4, 0, 0) | (5, 4, 2, 0) => is_read,
        // The TCM regions of the ARM926EJ-S.
        (9, 0, 1, _) => is_read && is_pre_v6,
        _ => false,
    };
    if is_control_register {
        " of a control register"
    } else {
        ""
    }
}

/// Whether an A32 data-processing instruction has the S bit and writes the
/// PC.
fn is_data_processing_return(insn: &DecodedInsn) -> bool {
    let raw = insn.raw;
    !insn.state.is_thumb()
        && raw >> 28 != 15
        && raw >> 26 & 3 == 0
        && raw >> 20 & 1 != 0
        && raw >> 23 & 3 != 2
        && raw >> 12 & 15 == 15
        && (raw >> 25 & 1 != 0 || raw & 0x90 != 0x90)
}

/// Whether the architecture leaves the encoding UNPREDICTABLE. The rule is
/// wider than the architecture's: it covers every encoding that
/// - names R15, or in a 32-bit Thumb one R13, where some instruction of its
///   class must not;
/// - transfers its base register and also writes it back;
/// - writes back the base register of a transfer of the User registers;
/// - has an unusual register list; or
/// - does not have ones in a field that should be one.
fn is_unpredictable(insn: &DecodedInsn) -> bool {
    if insn.size == 4
        && let Some(answer) = is_unpredictable_vector(insn.raw, insn.state.is_thumb())
    {
        return answer;
    }
    match (insn.state.is_thumb(), insn.size) {
        (false, _) => is_unpredictable_a32(insn.raw),
        // PUSH, POP, LDM and STM with an empty register list, and IT with
        // the condition 0b1111 or an else case of the condition 0b1110.
        (true, 2) => match insn.raw >> 12 & 15 {
            0b1011 => insn.raw & 0x05ff == 0x0400 || insn.raw & 0x0fe0 == 0x0fe0,
            0b1100 => insn.raw & 0xff == 0,
            _ => false,
        },
        (true, _) => is_unpredictable_t32(insn.raw),
    }
}

/// The rule for VFP and Advanced SIMD instructions, or `None` for the others.
/// Most of their fields name extension registers, of which none is special.
fn is_unpredictable_vector(raw: u32, thumb: bool) -> Option<bool> {
    let field = |shift: u32| raw >> shift & 15;
    let is_core = |shift: u32| field(shift) == 15 || thumb && field(shift) == 13;
    let (data_processing, elements) = if thumb {
        (raw >> 24 & 0xef == 0xef, 0xf9)
    } else {
        (raw >> 25 == 0b111_1001, 0xf4)
    };
    if data_processing {
        return Some(false);
    }
    if raw >> 24 == elements && raw >> 20 & 1 == 0 {
        return Some(field(16) == 15);
    }
    let is_coprocessor = raw >> 26 & 3 == 3 && raw >> 24 & 15 != 15;
    if !is_coprocessor || field(8) >> 2 != 0b10 {
        return None;
    }
    let is_unconditional = raw >> 28 == 15;
    let is_transfer = raw >> 25 & 1 == 0;
    let is_core_pair = raw >> 21 & 0x7f == 0b110_0010;
    let is_core_move = !is_transfer && raw >> 4 & 1 != 0;
    Some(match () {
        () if is_unconditional => false,
        () if is_core_pair => is_core(12) || is_core(16),
        () if is_transfer => field(16) == 15,
        () => is_core_move && is_core(12),
    })
}

fn is_unpredictable_a32(raw: u32) -> bool {
    let field = |shift: u32| raw >> shift & 15;
    let names_pc = [0, 8, 12, 16].into_iter().any(|shift| field(shift) == 15);
    let writes_back = raw >> 24 & 1 == 0 || raw >> 21 & 1 != 0;
    let is_miscellaneous = raw & 0x0190_0000 == 0x0100_0000;
    match raw >> 25 & 7 {
        0b000 if raw & 0x0180_00f0 == 0x0180_0090 => {
            // Exclusives and ordered transfers.
            let is_ordered_store = raw >> 20 & 1 == 0 && raw >> 8 & 3 == 0;
            let (reserved, register) = if raw >> 20 & 1 != 0 {
                (field(0), field(12))
            } else if is_ordered_store {
                (field(12), field(0))
            } else {
                (15, field(0).max(field(12)))
            };
            raw >> 10 & 3 != 3 || reserved != 15 || register == 15 || field(16) == 15
        }
        0b000 if raw & 0x90 == 0x90 => {
            let is_transfer = raw & 0x60 != 0;
            let is_dual = raw >> 20 & 1 == 0 && raw & 0x40 != 0;
            names_pc
                || is_transfer && writes_back && field(12) == field(16)
                || is_dual && (field(12) & 1 != 0 || field(12) == 14)
        }
        0b000 if raw & 0x10 != 0 || is_miscellaneous => names_pc,
        0b001 if is_miscellaneous => field(12) == 15,
        0b010 | 0b011 => names_pc || writes_back && field(12) == field(16),
        0b100 => {
            let base = field(16);
            let has_writeback = raw >> 21 & 1 != 0;
            let is_return = raw >> 20 & 1 != 0 && raw >> 15 & 1 != 0;
            let is_of_user = raw >> 28 != 15 && raw >> 22 & 1 != 0 && !is_return;
            raw & 0xffff == 0 || base == 15 || has_writeback && (is_of_user || raw >> base & 1 != 0)
        }
        // The numbers of the Wireless MMX registers go up to 15.
        0b110 if field(8) < 2 => field(16) == 15,
        0b111 if field(8) < 2 => raw >> 4 & 1 != 0 && field(12) == 15,
        0b110 | 0b111 => names_pc,
        _ => false,
    }
}

fn is_unpredictable_t32(raw: u32) -> bool {
    let is_special = |shift: u32| matches!(raw >> shift & 15, 13 | 15);
    let base = raw >> 16 & 15;
    let names_special = [0, 8, 12, 16].into_iter().any(is_special);
    match raw >> 25 & 15 {
        // Multiple transfers.
        0b0100 if raw >> 22 & 1 == 0 => {
            let list = raw & 0xffff;
            let unusual = list.count_ones() < 2 || list >> 13 & 1 != 0 || list >> 14 == 3;
            unusual || base == 15 || raw >> 21 & 1 != 0 && list >> base & 1 != 0
        }
        // Single, dual and exclusive transfers.
        0b0100 | 0b1100 => names_special || base == raw >> 12 & 15,
        // Data processing with a shifted register. Moves have ones in Rn.
        0b0101 => {
            let is_move = matches!(raw >> 21 & 15, 0b0010 | 0b0011);
            [0, 8].into_iter().any(is_special)
                || base == 13
                || base == 15 && !is_move
                || raw >> 15 & 1 != 0
        }
        // Bitfields and saturation. BFC has ones in Rn.
        0b1001 | 0b1011 if raw >> 24 & 1 != 0 && raw >> 15 & 1 == 0 => {
            let is_insertion = raw >> 20 & 15 == 0b0110;
            is_special(8)
                || base == 13
                || base == 15 && !is_insertion
                || raw >> 26 & 1 != 0
                || raw >> 5 & 1 != 0
        }
        // Data processing of registers. Extensions have ones in Rn.
        0b1101 if raw >> 24 & 1 == 0 => {
            let is_extension = raw >> 23 & 1 == 0 && raw >> 7 & 1 != 0;
            [0, 8].into_iter().any(is_special) || base == 13 || base == 15 && !is_extension
        }
        _ => names_special,
    }
}

impl Census {
    /// Classifies the instruction in `bytes` at the PC of `env`.
    fn add(&mut self, env: &TestEnv, bytes: &[u8]) {
        let mut trial = env.clone();
        trial.load(CODE, bytes);
        let config = region_config(&mut trial);
        let thumb = trial.cpu.cpsr.t;
        let start = Start::of_jump(u64::from(CODE | u32::from(thumb)));
        let mut raw = [0; 4];
        raw[..bytes.len()].copy_from_slice(bytes);
        let word = u32::from_le_bytes(raw);
        let known = KnownCode {
            is_compiled: |_, _| false,
            is_unpairable: |_| false,
        };
        let Some(discovery) = discover(&mut trial, &config, start, known) else {
            self.forms
                .insert("undiscovered".to_string(), (Class::Reject, word));
            return;
        };
        let op = &discovery.region.blocks[0].insns[0].op;
        let compiled = region::compile(&discovery.region, &config, 0);
        let class = match compiled.classes[0] {
            region::Class::Native => Class::Native,
            region::Class::Helper => Class::Helper,
            region::Class::Callout => Class::Callout,
            region::Class::Exit => Class::Exit,
        };
        let set = match (thumb, bytes.len()) {
            (false, _) => "A32",
            (true, 2) => "T16",
            (true, _) => "T32",
        };
        let (name, forms) = match &discovery.decoded[0] {
            None => (format!("{set} without a decoding"), &mut self.undefined),
            Some(insn) => {
                let name = if !thumb && insn.raw & 0x0e00_0fff == 0x0000_006f {
                    // One form for all operations: the carry shifted into the PC.
                    "A32 data processing with RRX of the PC".to_string()
                } else {
                    let mnemonic = insn.mnemonic.as_str().to_uppercase();
                    format!("{set} {mnemonic}{}", variant(insn, op, config.profile))
                };
                let forms = if class != Class::Native && !Self::is_defined(&trial) {
                    &mut self.undefined
                } else if is_unpredictable(insn) {
                    &mut self.unpredictable
                } else {
                    &mut self.forms
                };
                (name, forms)
            }
        };
        let form = forms.entry(name).or_insert((class, word));
        if class >= form.0 {
            *form = (class, word);
        }
    }

    /// Whether the interpreter does not take an undefined instruction
    /// exception.
    fn is_defined(env: &TestEnv) -> bool {
        let mut trial = env.clone();
        trial.takes_exceptions = false;
        interpret(&mut trial, 1);
        !trial.event.as_ref().is_some_and(|event| {
            event.contains("Undefined") || event.starts_with("decode") || event.contains("Unknown")
        })
    }

    /// Adds the forms of which only UNPREDICTABLE encodings were found.
    fn finish(&mut self) {
        for (name, form) in &self.unpredictable {
            self.forms.entry(name.clone()).or_insert(*form);
        }
    }

    /// Prints the number of `forms` of the instruction set `set` in each
    /// class.
    fn print_counts(guest: &str, set: &str, forms: &BTreeMap<String, Form>) {
        let host = std::env::consts::ARCH;
        let count = |class| {
            let of_set = forms.iter().filter(|(name, _)| name.starts_with(set));
            of_set.filter(|(_, (of, _))| *of == class).count()
        };
        let [native, helper, callout, exit, reject] = Class::ALL.map(count);
        let total = native + helper + callout + exit + reject;
        println!(
            "[census] guest={guest} host={host} total={total} native={native} helper={helper} \
             callout={callout} exit={exit} reject={reject}"
        );
    }

    fn report(&self, guest: &str, set: &str) {
        Self::print_counts(guest, set, &self.forms);
        Self::print_counts(&format!("{guest}-unpredictable"), set, &self.unpredictable);
        Self::print_counts(&format!("{guest}-undefined"), set, &self.undefined);
        if let Some(listed) = std::env::var_os("RAX_A32_CENSUS") {
            let lists_native = listed == "all";
            let print = |forms: &BTreeMap<String, Form>, suffix: &str| {
                for (name, (class, word)) in forms {
                    if name.starts_with(set) && (lists_native || *class != Class::Native) {
                        println!("  {class:?} {name}{suffix} {word:#010x}");
                    }
                }
            };
            print(&self.forms, "");
            print(&self.unpredictable, " (unpredictable)");
            print(&self.undefined, " (undefined)");
        }
    }

    /// Checks that the interpreter runs only the forms in [`EXITS`] and
    /// [`CALLOUTS`], and that only those in [`HELPERS`] always call a helper. A
    /// host without an optional extension may call one for other forms, too, and
    /// these CPUs call one for `more_helpers`. Any UNPREDICTABLE encoding may
    /// call one.
    fn check(&self, more_helpers: &[(&str, &str)]) {
        let has_extensions = host_has_every_extension();
        let mut unexpected = Vec::new();
        let is_in = |name: &str, list: &[(&str, &str)]| {
            let form = name.split_once(' ').map_or("", |(_, form)| form);
            list.iter().any(|(listed, _)| *listed == form)
        };
        for (name, (class, word)) in &self.unpredictable {
            let is_listed = is_in(name, EXITS) || is_in(name, CALLOUTS);
            if !is_listed && !matches!(class, Class::Native | Class::Helper) {
                unexpected.push(format!("UNPREDICTABLE {name} {word:#010x} is {class:?}"));
            }
        }
        for (name, (class, word)) in &self.undefined {
            if *class != Class::Helper {
                unexpected.push(format!("undefined {name} {word:#010x} is {class:?}"));
            }
        }
        for (name, (class, word)) in &self.forms {
            let is_in = |list: &[(&str, &str)]| is_in(name, list);
            let calls_helper = is_in(HELPERS) || is_in(more_helpers);
            let expected = if is_in(EXITS) {
                Class::Exit
            } else if is_in(CALLOUTS) {
                Class::Callout
            } else if calls_helper {
                Class::Helper
            } else {
                Class::Native
            };
            let is_missing = (*class, expected) == (Class::Helper, Class::Native);
            if *class != expected && (has_extensions || !is_missing) {
                unexpected.push(format!(
                    "{name} {word:#010x} is {class:?}, not {expected:?}"
                ));
            }
        }
        assert_eq!(unexpected, Vec::<String>::new());
    }

    /// Runs each form that calls a helper. The runtime can hand such an
    /// instruction to the interpreter after all, which the class does not
    /// show.
    fn run_helpers(&self, cpus: &[TestEnv]) {
        /// A PC and CPSR of Supervisor mode with the T bit, for returns.
        const RETURN: u32 = 0x33;
        let forms = self.forms.iter().map(|(name, form)| (name, form, false));
        let unpredictable = self.unpredictable.iter();
        let unpredictable = unpredictable.map(|(name, form)| (name, form, true));
        for (name, (class, word), is_unpredictable) in forms.chain(unpredictable) {
            if *class != Class::Helper {
                continue;
            }
            let word = &without_index_shift(name, *word);
            let mut runs = 0;
            let mut is_shown = false;
            // With an odd offset or the PC as the base, an access is aligned
            // only for some of these addresses.
            let offsets = (0..8).flat_map(|offset| cpus.iter().map(move |cpu| (offset, cpu)));
            for (offset, cpu) in offsets {
                if offset != 0 && is_shown {
                    break;
                }
                let pc = 0x1000 + (offset & 4);
                let mut env = cpu.clone();
                env.takes_exceptions = true;
                env.move_ram(0);
                env.load_words(0x2f00, &[RETURN; 0x80]);
                env.load_words(pc, &[*word]);
                env.cpu.cpsr.t = !name.starts_with("A32");
                env.cpu.regs[..15].fill(0x3000 + offset);
                env.cpu.regs[15] = pc;
                env.cpu.spsr_svc = Psr::from_u32(RETURN);
                env.cpu.send_event(true);
                if !Self::is_defined(&env) {
                    continue;
                }
                let mut trial = env.clone();
                interpret(&mut trial, 1);
                // The instructions after it are zero, wherever it leads to.
                let stats = check(&env, 200, &|| format!("{name} {word:#010x}"));
                runs += 1;
                // An UNPREDICTABLE transfer can have an address that faults
                // or write the code that follows it.
                let is_abort = trial.cpu.cpsr.mode == ProcessorMode::Abort as u8;
                let faults = trial.event.is_some() || is_abort;
                let calls = stats.system + stats.helpers;
                let is_expected = if is_unpredictable {
                    faults || stats.callouts == 0 && calls != 0
                } else {
                    stats.callouts == 0 && calls == 1
                };
                assert!(is_expected, "{name} {word:#010x}: {stats:?}");
                is_shown |= stats.callouts == 0 && calls != 0;
            }
            assert_ne!(runs, 0, "{name} {word:#010x} is undefined on each CPU");
            assert!(is_shown, "{name} {word:#010x} faults on each CPU");
        }
    }

    /// Runs each undefined form with a handler for its exception. The runtime
    /// has to raise the exception, and native code goes on in the handler.
    fn run_undefined(&self, cpus: &[TestEnv]) {
        const PROGRAM: u32 = 0x1000;
        /// The instruction and 30 rounds of the handler.
        const BUDGET: u32 = 61;
        for (name, (_, word)) in &self.undefined {
            let mut runs = 0;
            for cpu in cpus {
                let mut env = cpu.clone();
                env.move_ram(0);
                env.load_words(4, &[0xe281_1001, 0xeaff_fffd]); // add r1, r1, #1; b .-4
                env.load_words(PROGRAM, &[*word]);
                env.cpu.cpsr.t = !name.starts_with("A32");
                env.cpu.regs[..15].fill(0x3000);
                env.cpu.regs[15] = PROGRAM;
                if Self::is_defined(&env) {
                    continue;
                }
                env.takes_exceptions = true;
                let stats = check(&env, BUDGET, &|| format!("{name} {word:#010x}"));
                let steps = stats.callouts + stats.interpreted_instructions;
                assert_eq!(
                    (stats.exceptions, steps, stats.native_instructions),
                    (1, 0, 60),
                    "{name} {word:#010x}: {stats:?}"
                );
                runs += 1;
            }
            assert_ne!(runs, 0, "{name} {word:#010x} is defined on each CPU");
        }
    }
}

/// The A32 load or store `word` with its index register as it is. Shifted, the
/// PC as an index leads out of memory.
fn without_index_shift(name: &str, word: u32) -> u32 {
    // With bit 4, these are the media instructions.
    let has_index = name.starts_with("A32") && word & 0x0e00_0010 == 0x0600_0000;
    if has_index { word & !0xfe0 } else { word }
}

/// Whether the host has all optional instructions that region code uses.
fn host_has_every_extension() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as detected;
        detected!("fp16")
            && detected!("fhm")
            && detected!("aes")
            && detected!("pmull")
            && detected!("sha2")
            && detected!("rdm")
            && detected!("dotprod")
            && detected!("i8mm")
            && detected!("fcma")
            && detected!("bf16")
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as detected;
        detected!("f16c")
            && detected!("fma")
            && detected!("avx2")
            && detected!("aes")
            && detected!("pclmulqdq")
    }
}

impl Census {
    /// Classifies the A32 encodings on the CPU of `env`.
    fn add_a32(&mut self, env: &TestEnv, random: &mut Random) {
        for opcode in 0..0x100u32 {
            for operation in 0..0x10u32 {
                for condition in [0xe000_0000, 0xf000_0000u32] {
                    for sample in 0..SAMPLES {
                        let mut fields = random.word() & 0x000f_ff0f;
                        if opcode >> 3 == 0b11 && operation == 9 && sample % 2 == 0 {
                            // The fields of an exclusive that should be one.
                            let loads = opcode & 1 != 0;
                            fields |= if loads { 0x0c0f } else { 0x0c00 };
                        }
                        let word = condition | opcode << 20 | operation << 4 | fields;
                        self.add(env, &word.to_le_bytes());
                    }
                }
            }
        }
        let vectors = sparse_vector_words(random);
        for word in SPARSE_A32.iter().chain(&vectors) {
            self.add(env, &word.to_le_bytes());
        }
    }

    /// Classifies the Thumb encodings on the CPU of `env`.
    fn add_thumb(&mut self, env: &TestEnv, random: &mut Random) {
        let mut env = env.clone();
        env.cpu.cpsr.t = true;
        let has_thumb2 = env.cpu.core_profile().has_thumb2();
        for halfword in 0..=u16::MAX {
            if !has_thumb2 || !ThumbDecoder::is_32bit_instruction(halfword) {
                self.add(&env, &halfword.to_le_bytes());
                continue;
            }
            for sample in 0..SAMPLES {
                let mut second = random.word() as u16;
                if halfword >> 8 == 0xfa && sample % 2 == 0 {
                    // The field that is one in operations on registers.
                    second |= 0xf000;
                }
                let word = u32::from(second) << 16 | u32::from(halfword);
                self.add(&env, &word.to_le_bytes());
            }
        }
        if !has_thumb2 {
            return;
        }
        for word in SPARSE_T32 {
            self.add(&env, &word.rotate_left(16).to_le_bytes());
        }
        for word in sparse_vector_words(random) {
            self.add(&env, &thumb_vector(word).to_le_bytes());
        }
    }
}

#[test]
fn a32_census() {
    println!("seed {SEED:#x}");
    let mut random = Random::fixed(SEED);
    let mut census = Census::default();
    for env in cpus() {
        census.add_a32(&env, &mut random);
    }
    census.finish();
    census.report("a32", "A32");
    census.check(&[]);
    census.run_helpers(&cpus());
    census.run_undefined(&cpus());
    assert!(census.forms.len() > 440);
}

/// The forms of each architecture version before the ones of [`cpus`].
#[test]
fn census_of_older_architectures() {
    println!("seed {SEED:#x}");
    let profiles = [
        ("v4t", Aarch32CoreProfile::for_isa(Aarch32Isa::V4T), 100),
        ("v5te", Aarch32CoreProfile::arm926ejs(true), 160),
        (
            "xscale",
            Aarch32CoreProfile::for_isa(Aarch32Isa::Xscale),
            120,
        ),
        (
            "iwmmxt2",
            Aarch32CoreProfile::for_isa(Aarch32Isa::Iwmmxt2),
            120,
        ),
        ("v6", Aarch32CoreProfile::arm1136_v6(), 200),
        ("v6k", Aarch32CoreProfile::arm1176_v6k(), 200),
        ("v7a-base", Aarch32CoreProfile::cortex_a9_v7a(), 400),
    ];
    for (name, profile, least) in profiles {
        let mut random = Random::fixed(SEED);
        let env = privileged(profile);
        let mut census = Census::default();
        census.add_a32(&env, &mut random);
        census.add_thumb(&env, &mut random);
        census.finish();
        for set in ["A32", "T16", "T32"] {
            if set != "T32" || profile.has_thumb2() {
                census.report(&format!("{}-{name}", set.to_lowercase()), set);
            }
        }
        census.check(if profile.has_edsp() {
            &[]
        } else {
            &[(
                "MSR",
                "must not write the Q flag, which these CPUs do not have",
            )]
        });
        let cpus = [env];
        census.run_helpers(&cpus);
        census.run_undefined(&cpus);
        let forms = census.forms.len();
        assert!(forms > least, "{name}: {forms} forms");
    }
}

/// The rule of [`is_unpredictable`] also sets aside legal encodings that name
/// the stack pointer or the program counter. Compilers use these, so no form
/// may hide that they are not native. The words are from `llvm-mc`.
#[test]
fn legal_uses_of_the_stack_pointer_and_program_counter_are_native() {
    const A32: &[u32] = &[
        0xe59d_0004, // ldr r0, [sp, #4]
        0xe58d_0004, // str r0, [sp, #4]
        0xe52d_e004, // str lr, [sp, #-4]!
        0xe49d_f004, // ldr pc, [sp], #4
        0xe79f_f102, // ldr pc, [pc, r2, lsl #2]
        0x979f_f103, // ldrls pc, [pc, r3, lsl #2]
        0xe08f_f103, // add pc, pc, r3, lsl #2
        0xe08f_0000, // add r0, pc, r0
        0xe28f_e004, // add lr, pc, #4
        0xe59f_0010, // ldr r0, [pc, #16]
        0xe79f_0001, // ldr r0, [pc, r1]
        0xe7df_0001, // ldrb r0, [pc, r1]
        0xe1df_01b0, // ldrh r0, [pc, #16]
        0xe1cf_01d0, // ldrd r0, r1, [pc, #16]
        0xe1cd_00d8, // ldrd r0, r1, [sp, #8]
        0xe16d_00f8, // strd r0, r1, [sp, #-8]!
        0xe1a0_f00e, // mov pc, lr
        0xe1a0_000f, // mov r0, pc
        0xe1a0_e00f, // mov lr, pc
        0xe12f_ff1e, // bx lr
        0xe92d_41f0, // push {r4-r8, lr}
        0xe8bd_81f0, // pop {r4-r8, pc}
        0xe89d_a800, // ldm sp, {r11, sp, pc}
        0xe92d_d800, // stmdb sp!, {r11, r12, lr, pc}
        0xe88d_0007, // stm sp, {r0-r2}
        0xe24d_d010, // sub sp, sp, #16
        0xe04d_d101, // sub sp, sp, r1, lsl #2
        0xe15d_0001, // cmp sp, r1
        0xed9f_0b04, // vldr d0, [pc, #16]
        0xed9d_8b02, // vldr d8, [sp, #8]
        0xed2d_8b04, // vpush {d8, d9}
        0xecbd_8b04, // vpop {d8, d9}
        0xf42d_0a0f, // vld1.8 {d0, d1}, [sp]
        0xe19d_0f9f, // ldrex r0, [sp]
        0xe18d_1f90, // strex r1, r0, [sp]
        0xeef1_fa10, // vmrs apsr_nzcv, fpscr
        0xeef1_0a10, // vmrs r0, fpscr
        0xee1d_0f70, // mrc p15, 0, r0, c13, c0, 3
        0xe128_f000, // msr apsr_nzcvq, r0
        0xe10f_0000, // mrs r0, apsr
    ];
    const T32: &[u32] = &[
        0xf8dd_0004, // ldr.w r0, [sp, #4]
        0xf8cd_0004, // str.w r0, [sp, #4]
        0xe9dd_0102, // ldrd r0, r1, [sp, #8]
        0xe9cd_0102, // strd r0, r1, [sp, #8]
        0xe96d_4504, // strd r4, r5, [sp, #-16]!
        0xe8fd_4504, // ldrd r4, r5, [sp], #16
        0xf85d_fb04, // ldr.w pc, [sp], #4
        0xf85d_eb04, // ldr.w lr, [sp], #4
        0xf84d_ed04, // str.w lr, [sp, #-4]!
        0xe92d_41f0, // push.w {r4-r8, lr}
        0xe8bd_81f0, // pop.w {r4-r8, pc}
        0xe88d_0007, // stm.w sp, {r0-r2}
        0xe89d_0007, // ldm.w sp, {r0-r2}
        0xf10d_0d10, // add.w sp, sp, #16
        0xf5ad_7d00, // sub.w sp, sp, #512
        0xf20d_30e8, // addw r0, sp, #1000
        0xf2ad_30e8, // subw r0, sp, #1000
        0xeb0d_0081, // add.w r0, sp, r1, lsl #2
        0xebad_0d01, // sub.w sp, sp, r1
        0xf1bd_0f40, // cmp.w sp, #64
        0xebbd_0f01, // cmp.w sp, r1
        0xea4f_000d, // mov.w r0, sp
        0xea4f_0d00, // mov.w sp, r0
        0xf8df_0010, // ldr.w r0, [pc, #16]
        0xf8df_f010, // ldr.w pc, [pc, #16]
        0xf850_f021, // ldr.w pc, [r0, r1, lsl #2]
        0xf89d_0004, // ldrb.w r0, [sp, #4]
        0xf88d_0004, // strb.w r0, [sp, #4]
        0xf8bd_0004, // ldrh.w r0, [sp, #4]
        0xf8ad_0004, // strh.w r0, [sp, #4]
        0xf99d_0004, // ldrsb.w r0, [sp, #4]
        0xf9bd_0004, // ldrsh.w r0, [sp, #4]
        0xe9df_0104, // ldrd r0, r1, [pc, #16]
        0xf20f_0010, // adr.w r0, #16
        0xed9f_0b04, // vldr d0, [pc, #16]
        0xed9d_8b02, // vldr d8, [sp, #8]
        0xed8d_8b02, // vstr d8, [sp, #8]
        0xed2d_8b04, // vpush {d8, d9}
        0xecbd_8b04, // vpop {d8, d9}
        0xf92d_0a0f, // vld1.8 {d0, d1}, [sp]
        0xf90d_0a0d, // vst1.8 {d0, d1}, [sp]!
        0xe85d_0f01, // ldrex r0, [sp, #4]
        0xe84d_0101, // strex r1, r0, [sp, #4]
        0xeef1_fa10, // vmrs apsr_nzcv, fpscr
        0xee1d_0f70, // mrc p15, 0, r0, c13, c0, 3
        0xf380_8800, // msr apsr_nzcvq, r0
        0xf3ef_8000, // mrs r0, apsr
        0xe8df_f000, // tbb [pc, r0]
        0xe8df_f010, // tbh [pc, r0, lsl #1]
    ];
    for mut env in cpus() {
        env.cpu.change_mode(ProcessorMode::User);
        env.cpu.cpsr.mode = ProcessorMode::User as u8;
        for (thumb, words) in [(false, A32), (true, T32)] {
            env.cpu.cpsr.t = thumb;
            for &word in words {
                let stored = if thumb { word.rotate_left(16) } else { word };
                let mut census = Census::default();
                census.add(&env, &stored.to_le_bytes());
                let forms = census.forms.values().chain(census.unpredictable.values());
                let classes: Vec<Class> = forms.map(|(class, _)| *class).collect();
                assert_eq!(classes, [Class::Native], "{word:#010x} thumb={thumb}");
            }
        }
    }
}

#[test]
fn thumb_census() {
    println!("seed {SEED:#x}");
    let mut random = Random::fixed(SEED);
    let mut census = Census::default();
    for env in cpus() {
        census.add_thumb(&env, &mut random);
    }
    census.finish();
    census.report("t16", "T16");
    census.report("t32", "T32");
    census.check(&[]);
    census.run_helpers(&cpus());
    census.run_undefined(&cpus());
    assert!(census.forms.len() > 470);
}
