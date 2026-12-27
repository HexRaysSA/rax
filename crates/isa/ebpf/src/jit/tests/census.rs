//! Execution class of every instruction form of every dialect.
//!
//! A form is an opcode with the subtype that other fields select. Each form
//! runs once in the interpreter and once natively. A form is native when the
//! generated code completes it, a helper when it calls the runtime or a
//! function of the host and goes on, a callout when the interpreter executes
//! it between two parts of the native code, an exit when native code does not
//! go on behind it, and rejected when it does not compile.

use std::collections::BTreeMap;

use rax_model_ebpf::decode::{BinAluOp, EbpfInsn, EbpfOp, decode_insn};
use rax_model_ebpf::platform::EbpfMap;
use rax_smir::lower::cross::ebpf::EbpfSiteAction;

use super::*;

const TEXT: u64 = 0x100;
const DATA: u64 = 0x4000;
const FRAME: u64 = 0x8000;
/// Address of the function that calls reach, two slots into the program.
const FUNCTION: u64 = TEXT + 16;
/// Key of a helper and of a map, and the slot distance to [`FUNCTION`].
const HELPER: i32 = 1;
/// Key of a function in the registry of SBPF V0 to V2.
const REGISTERED: i32 = 0x1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Native,
    Helper,
    Callout,
    Exit,
    Reject,
}

/// Opcode, mnemonic and subtype.
type Form = (u8, &'static str, i32);

/// The form of `insn`, or `None` when its fields only repeat another one.
fn form(insn: &EbpfInsn, dialect: EbpfDialect) -> Option<Form> {
    let solana = dialect.is_solana();
    let subtype = match insn.op {
        // SBPF ignores the source field.
        EbpfOp::LoadImm64 { src_type, .. } if solana => (src_type == 0).then_some(0)?,
        EbpfOp::LoadImm64 { src_type, .. } => i32::from(src_type),
        EbpfOp::BinAlu {
            op:
                BinAluOp::Mov {
                    sign_extend_from_bits: Some(bits),
                    ..
                },
            ..
        } => i32::from(bits),
        EbpfOp::CallImm { src_kind, imm } => {
            let registry = dialect
                .sbpf_version()
                .is_some_and(|version| !version.static_syscalls());
            match (registry, src_kind, imm) {
                (true, 0, HELPER) => 0,
                (true, 0, REGISTERED) => 1,
                (true, ..) => return None,
                (false, _, HELPER) => i32::from(src_kind),
                (false, ..) => return None,
            }
        }
        _ => 0,
    };
    Some((insn.opc, insn.mnemonic(), subtype))
}

/// One encoding of every form that decodes.
fn forms(dialect: EbpfDialect, endian: Endian) -> BTreeMap<Form, Vec<u8>> {
    // Immediates that select a width, an atomic operator, a call target, or
    // the register of an SBPF V0 to V1 CALLX.
    const IMMEDIATES: [i32; 16] = [
        1, 16, 32, 64, 0, 0x40, 0x41, 0x50, 0x51, 0xa0, 0xa1, 0xe1, 0xf1, 7, 8, REGISTERED,
    ];
    let mut forms = BTreeMap::new();
    for opcode in 0..=u8::MAX {
        // The registers of an indirect call hold the address of a function.
        // Elsewhere the source register selects a subtype.
        let registers = if opcode == 0x8d {
            vec![(0, 7), (7, 0), (0, 0)]
        } else {
            let subtypes = (0..=6).map(|src| (2, src));
            subtypes.chain([(0, 0), (0, 1), (0, 2)]).collect()
        };
        for (dst, src) in registers {
            for offset in [0, 1, 8, 16, 32] {
                for imm in IMMEDIATES {
                    let mut bytes = slot(endian, opcode, dst, src, offset, imm).to_vec();
                    if opcode == 0x18 {
                        bytes.extend(slot(endian, 0, 0, 0, 0, 0));
                    }
                    let Ok(insn) = decode_insn(&bytes, dialect, endian) else {
                        continue;
                    };
                    // Jumps skip one instruction, and register calls use the
                    // register that holds a function.
                    let wanted = match insn.op {
                        EbpfOp::Jump { offset_insns } => offset_insns == 1,
                        EbpfOp::JumpCond { offset_insns, .. } => offset_insns == 1,
                        EbpfOp::CallReg { target_reg } => target_reg == 7,
                        _ => true,
                    };
                    if !wanted {
                        continue;
                    }
                    if let Some(form) = form(&insn, dialect) {
                        forms.entry(form).or_insert(bytes);
                    }
                }
            }
        }
    }
    forms
}

fn prepared_cpu(dialect: EbpfDialect, endian: Endian) -> EbpfCpu {
    let mut config = EbpfConfig {
        dialect,
        endian,
        stack_frame_size: 256,
        ..EbpfConfig::default()
    };
    let map = EbpfMap {
        address: 0x1234,
        value_address: Some(DATA),
    };
    config.platform.maps_by_fd.insert(HELPER, map);
    config.platform.maps_by_idx.insert(HELPER, map);
    config.platform.variables.insert(HELPER, DATA);
    let mut cpu = EbpfCpu::new(config);
    cpu.regs.r = [DATA; 11];
    cpu.regs.r[7] = FUNCTION;
    cpu.regs.r[10] = FRAME;
    cpu.regs.pc = TEXT;
    cpu.register_function(REGISTERED as u32, FUNCTION);
    cpu.register_syscall(HELPER as u32, |registers, _| Ok(registers[1] + 1));
    cpu.register_btf_helper(HELPER as u32, |registers, _| Ok(registers[1] + 2));
    cpu
}

fn classify(form: Form, encoding: &[u8], dialect: EbpfDialect, endian: Endian) -> Class {
    let mut program = encoding.to_vec();
    for _ in 0..4 {
        program.extend(slot(endian, 0x95, 0, 0, 0, 0));
    }
    let new_memory = || {
        let mut memory = FlatMemory::new(0x1_0000);
        memory.load(TEXT as usize, &program);
        memory
    };
    let mut expected = prepared_cpu(dialect, endian);
    let expected_exit = expected.run(&mut new_memory());
    assert!(
        matches!(expected_exit, EbpfExit::Exit { .. }),
        "{form:x?} does not finish: {expected_exit:?}"
    );

    let mut cpu = prepared_cpu(dialect, endian);
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut cpu, &mut new_memory());
    assert_eq!(
        observe(exit, &cpu),
        observe(expected_exit, &expected),
        "{form:x?}"
    );
    let stats = *jit.stats();
    if stats.rejections != 0 {
        return Class::Reject;
    }
    let windowed = jit.cache.block(TEXT, true).is_some();
    let entry = jit.cache.block(TEXT, windowed).unwrap();
    let sites = jit.cache.activation(entry, windowed).sites;
    let calls_host = sites
        .iter()
        .any(|site| site.pc == TEXT && matches!(site.action, EbpfSiteAction::Helper(_)));
    if stats.interpreted_instructions != 0 {
        if stats.native_instructions != 0 {
            Class::Callout
        } else {
            Class::Exit
        }
    } else if calls_host || stats.runtime_accesses != 0 {
        Class::Helper
    } else {
        Class::Native
    }
}

/// Print and check the census of one dialect. The only instructions that need
/// a function outside of the generated code are the calls of host functions.
fn census(guest: &str, dialect: EbpfDialect, endian: Endian, total: usize, helpers: &[Form]) {
    let forms = forms(dialect, endian);
    let mut classes: BTreeMap<Class, Vec<Form>> = BTreeMap::new();
    for (form, encoding) in &forms {
        let class = classify(*form, encoding, dialect, endian);
        classes.entry(class).or_default().push(*form);
    }
    let count = |class| classes.get(&class).map_or(0, Vec::len);
    println!(
        "[census] guest={guest} host={} total={} native={} helper={} callout={} exit={} reject={}",
        std::env::consts::ARCH,
        forms.len(),
        count(Class::Native),
        count(Class::Helper),
        count(Class::Callout),
        count(Class::Exit),
        count(Class::Reject),
    );
    let of = |class| classes.get(&class).map_or(&[][..], Vec::as_slice);
    assert_eq!(of(Class::Helper), helpers);
    for class in [Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(of(class), &[], "{class:?}");
    }
    assert_eq!(forms.len(), total, "{:x?}", forms.keys());
}

/// Helper by static identifier or syscall key.
const STATIC_HELPER: Form = (0x85, "call", 0);
/// Helper by BTF identifier.
const BTF_HELPER: Form = (0x85, "call", 2);

#[test]
fn rfc9669() {
    // LDDW 7, LDX 4 and sign-extending 3, ST 4, STX 4, atomics 20.
    let memory = 7 + 7 + 4 + 4 + 20;
    // Twelve binary operators and signed DIV and MOD with an immediate or a
    // register, NEG, and MOVSX.
    let alu32 = 24 + 4 + 1 + 2;
    let alu64 = 24 + 4 + 1 + 3;
    // LE, BE and BSWAP by 16, 32 and 64 bits.
    let swaps = 9;
    // JA and eleven conditions, for JMP and JMP32.
    let jumps = 2 * (1 + 22);
    // Three kinds of CALL, and EXIT.
    let calls = 3 + 1;
    let total = memory + alu32 + alu64 + swaps + jumps + calls;
    let helpers = [STATIC_HELPER, BTF_HELPER];
    let dialect = EbpfDialect::Rfc9669;
    census("ebpf-le", dialect, Endian::Little, total, &helpers);
    census("ebpf-be", dialect, Endian::Big, total, &helpers);
}

#[test]
fn solana_sbpf() {
    // LDX, ST and STX of four widths.
    let memory = 12;
    // JA and eleven conditions, two kinds of CALL, CALLX and EXIT.
    let control = 1 + 22 + 2 + 1 + 1;
    // Twelve binary operators and NEG per width, LE and BE by three widths,
    // and LDDW.
    let common = memory + control + 2 * (24 + 1) + 6 + 1;
    // V2 has no MUL, DIV, MOD, NEG, LE and LDDW. It adds HOR64 and twelve
    // operators of the PQR class.
    let v2 = memory + control + 2 * 18 + 3 + 1 + 24;
    // V3 adds eleven conditions of JMP32.
    let v3 = common + 22;
    for (guest, version, total) in [
        ("sbpf-v0", SbpfVersion::V0, common),
        ("sbpf-v1", SbpfVersion::V1, common),
        ("sbpf-v2", SbpfVersion::V2, v2),
        ("sbpf-v3", SbpfVersion::V3, v3),
        ("sbpf-v4", SbpfVersion::V4, v3),
    ] {
        let dialect = EbpfDialect::Solana(version);
        census(guest, dialect, Endian::Little, total, &[STATIC_HELPER]);
    }
}
