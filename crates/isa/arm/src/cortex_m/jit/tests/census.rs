//! How a region executes each form of each instruction.
//!
//! The encodings are all 16-bit ones, all accesses of special registers, and
//! the 32-bit ones with every value of the fields that select an operation. A
//! form is an operation with its operand kinds, access size and flag setting.
//! Encodings the interpreter refuses have none and are counted separately. The
//! class of a form is the worst class of its encodings in several modes of the
//! processor:
//! - `native`: native code. A slow path may call a helper.
//! - `helper`: native code that always calls a helper, or that ends for a
//!   function of the runtime and goes on behind it.
//! - `callout`: the interpreter runs the instruction. There is none.
//! - `exit`: the runtime executes the instruction, which stops the processor.
//! - `reject`: a region with this instruction does not compile.

use std::collections::BTreeMap;

use super::encodings::{
    Encoding, VARIANTS, features, narrow_encodings, system_encodings, wide_encodings,
    wide_operations,
};
use super::*;
use crate::cortex_m::execute::Fault;
use crate::cortex_m::jit::kind::{Addr, Exit, Kind, Operand};
use crate::cortex_m::jit::plan::{Loc, Mode, Size};
use crate::cortex_m::jit::region::{Marks, Region};

/// The encodings of each form that are compiled.
const COMPILED: u32 = 3;

/// The modes they are compiled for: every value of each field of [`Mode`].
const MODES: [Mode; 3] = [
    Mode {
        handler: false,
        privileged: true,
        process_stack: false,
        unaligned_trap: false,
        divide_trap: false,
        poll: true,
    },
    Mode {
        handler: false,
        privileged: false,
        process_stack: true,
        unaligned_trap: true,
        divide_trap: false,
        poll: false,
    },
    Mode {
        handler: true,
        privileged: true,
        process_stack: false,
        unaligned_trap: true,
        divide_trap: true,
        poll: true,
    },
];

/// The forms that stop the processor.
const EXITS: [(&str, &str); 2] = [
    (
        "Exit(Breakpoint)",
        "stops the processor or enters DebugMonitor",
    ),
    ("Exit(Sleep)", "suspends the processor"),
];

/// SVC, for which the runtime enters the exception, and the forms that can need
/// the exclusive monitor of the memory, which a helper uses. An LDREX and the
/// STREX that follows it on the usual paths do not, and neither does a CLREX
/// without a reservation.
const HELPERS: [&str; 8] = [
    "ClearExclusive",
    "Exit(Supervisor)",
    "LoadExclusive1",
    "LoadExclusive2",
    "LoadExclusive4",
    "StoreExclusive1",
    "StoreExclusive2",
    "StoreExclusive4",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Native,
    Helper,
    Exit,
    Reject,
}

fn operand(operand: Operand) -> String {
    match operand {
        Operand::Imm { .. } => "Imm".into(),
        Operand::Reg { amount: 0, .. } => "Reg".into(),
        Operand::Reg { shift, .. } => format!("Reg {shift:?}"),
    }
}

fn address(addr: Addr) -> &'static str {
    match addr {
        Addr::Const(_) => "Literal",
        Addr::Offset { .. } => "Offset",
        Addr::Index { .. } => "Index",
    }
}

fn flags(s: bool) -> &'static str {
    if s { "S" } else { "" }
}

/// The name of the form of `kind`.
fn form(kind: &Kind) -> String {
    match *kind {
        Kind::Alu {
            op,
            d,
            operand: second,
            s,
            ..
        } => {
            let target = if d.is_some() { "" } else { " compare" };
            format!("{op:?}{}{target} {}", flags(s), operand(second))
        }
        Kind::ShiftReg { shift, s, .. } => format!("{shift:?}{} by register", flags(s)),
        Kind::Mul { s, .. } => format!("Mul{}", flags(s)),
        Kind::MulAcc { subtract, .. } => format!("MulAcc subtract={subtract}"),
        Kind::LongMul { signed, acc, .. } => format!("LongMul signed={signed} {acc:?}"),
        Kind::Div { signed, .. } => format!("Div signed={signed}"),
        Kind::BitField { signed, .. } => format!("BitField signed={signed}"),
        Kind::BitInsert { n, .. } => format!("BitInsert clear={}", n.is_none()),
        Kind::Extend {
            n, what, signed, ..
        } => format!("Extend {what:?} signed={signed} add={}", n.is_some()),
        Kind::Unary { op, .. } => format!("{op:?}"),
        Kind::Saturate { shift, signed, .. } => format!("Saturate {shift:?} signed={signed}"),
        Kind::Saturate16 { signed, .. } => format!("Saturate16 signed={signed}"),
        Kind::SaturatingAdd {
            double, subtract, ..
        } => format!("SaturatingAdd double={double} subtract={subtract}"),
        Kind::Parallel { op, .. } => format!("{op:?}"),
        Kind::Pack { tb, .. } => format!("Pack tb={tb}"),
        Kind::HalfMul { a, product, .. } => format!("HalfMul {product:?} add={}", a.is_some()),
        Kind::HalfMulLong { product, .. } => format!("HalfMulLong {product:?}"),
        Kind::WideMul { a, m_top, .. } => format!("WideMul top={m_top} add={}", a.is_some()),
        Kind::HighMul {
            a, subtract, round, ..
        } => format!(
            "HighMul subtract={subtract} round={round} add={}",
            a.is_some()
        ),
        Kind::AbsDiffSum { a, .. } => format!("AbsDiffSum add={}", a.is_some()),
        Kind::Load {
            addr,
            size,
            signed,
            writeback,
            ..
        } => format!(
            "Load{size} {} signed={signed} writeback={}",
            address(addr),
            writeback.is_some()
        ),
        Kind::Store {
            addr,
            size,
            writeback,
            ..
        } => format!(
            "Store{size} {} writeback={}",
            address(addr),
            writeback.is_some()
        ),
        Kind::LoadPc { addr, writeback } => {
            format!("LoadPc {} writeback={}", address(addr), writeback.is_some())
        }
        Kind::LoadDual {
            addr, writeback, ..
        } => format!(
            "LoadDual {} writeback={}",
            address(addr),
            writeback.is_some()
        ),
        Kind::StoreDual { writeback, .. } => {
            format!("StoreDual writeback={}", writeback.is_some())
        }
        Kind::LoadMulti {
            list, writeback, ..
        } => format!(
            "LoadMulti pc={} writeback={}",
            list & 0x8000 != 0,
            writeback.is_some()
        ),
        Kind::StoreMulti { writeback, .. } => {
            format!("StoreMulti writeback={}", writeback.is_some())
        }
        Kind::LoadExclusive { size, .. } => format!("LoadExclusive{size}"),
        Kind::StoreExclusive { size, .. } => format!("StoreExclusive{size}"),
        Kind::Mrs { from, .. } => format!("Mrs {from:?}"),
        Kind::MsrApsr { nzcvq, ge, .. } => format!("MsrApsr nzcvq={nzcvq} ge={ge}"),
        Kind::Msr { to, .. } => format!("Msr {to:?}"),
        Kind::BranchCond { cond, .. } => format!("BranchCond {cond}"),
        Kind::CompareBranch { nonzero, .. } => format!("CompareBranch nonzero={nonzero}"),
        Kind::BranchExchange { m, link } => {
            format!("BranchExchange pc={} link={link}", m.is_none())
        }
        Kind::TableBranch { halfwords, .. } => format!("TableBranch halfwords={halfwords}"),
        Kind::It(_) => "It".into(),
        Kind::Const { .. } => "Const".into(),
        Kind::Movt { .. } => "Movt".into(),
        Kind::Select { .. } => "Select".into(),
        Kind::Branch { .. } => "Branch".into(),
        Kind::BranchLink { .. } => "BranchLink".into(),
        Kind::BranchRegister { .. } => "BranchRegister".into(),
        Kind::Nop
        | Kind::Yield
        | Kind::SendEvent
        | Kind::WaitForEvent
        | Kind::Barrier
        | Kind::InstructionBarrier
        | Kind::ClearExclusive
        | Kind::Cps { .. }
        | Kind::Exit(_) => format!("{kind:?}"),
    }
}

/// The class of `encoding`, in a region of it and `adds r0, #1` on both sides.
fn classify(cpu: &mut CortexMCpu, encoding: Encoding, kind: &Kind) -> Class {
    let mut code = vec![0x3001];
    code.extend(encoding.halfwords());
    code.extend([0x3001, BKPT]);
    write_code(cpu, CODE, &code);
    let features = features(cpu.variant());
    let entry = Loc::new(CODE, 0);
    for mode in MODES {
        for size in [Size::Full, Size::Steps] {
            let marks = Marks {
                stops: &cpu.stops,
                scattered: &Default::default(),
            };
            if Region::compile(cpu.memory(), entry, features, mode, size, 0, marks).is_err() {
                return Class::Reject;
            }
        }
    }
    match kind {
        Kind::LoadExclusive { .. }
        | Kind::StoreExclusive { .. }
        | Kind::ClearExclusive
        | Kind::Exit(Exit::Supervisor) => Class::Helper,
        Kind::Exit(_) => Class::Exit,
        _ => Class::Native,
    }
}

/// Whether the interpreter refuses `encoding`. Changes nothing but the code of
/// `cpu` in that case.
fn is_refused(cpu: &mut CortexMCpu, encoding: Encoding) -> bool {
    write_code(cpu, CODE, &encoding.halfwords());
    cpu.set_pc(CODE.into());
    matches!(
        cpu.execute_one(),
        Err(Fault::Undefined(_) | Fault::NoCoprocessor(_))
    )
}

#[test]
fn every_instruction_runs_inside_a_region() {
    let mut wide: Vec<_> = wide_operations().collect();
    wide.extend(system_encodings());
    let mut forms: BTreeMap<String, (Class, u32)> = BTreeMap::new();
    for variant in VARIANTS {
        let mut cpu = new_cpu(variant);
        let mut interpreter = new_cpu(variant);
        interpreter.jit = None;
        let (mut encodings, mut undefined) = (0, 0);
        for encoding in narrow_encodings().chain(wide.iter().copied()) {
            encodings += 1;
            // The address of the instruction that `classify` compiles.
            let kind = encoding.kind(CODE + 2, 0, variant);
            if kind == Kind::Exit(Exit::Undefined) {
                assert!(
                    is_refused(&mut interpreter, encoding),
                    "{variant:?} only interprets {encoding:x?}"
                );
                undefined += 1;
                continue;
            }
            let (worst, compiled) = forms.entry(form(&kind)).or_insert((Class::Native, 0));
            if *compiled < COMPILED {
                *compiled += 1;
                *worst = classify(&mut cpu, encoding, &kind).max(*worst);
            }
        }
        println!(
            "[census] guest=cortex-m host={} {variant:?}: {undefined} of {encodings} encodings \
             without an implementation in the interpreter",
            std::env::consts::ARCH,
        );
    }

    let names = |class| -> Vec<&str> {
        forms
            .iter()
            .filter(|(_, (worst, _))| *worst == class)
            .map(|(name, _)| name.as_str())
            .collect()
    };
    let count = |class| names(class).len();
    println!(
        "[census] guest=cortex-m host={} total={} native={} helper={} callout=0 exit={} reject={}",
        std::env::consts::ARCH,
        forms.len(),
        count(Class::Native),
        count(Class::Helper),
        count(Class::Exit),
        count(Class::Reject),
    );
    assert_eq!(names(Class::Reject), Vec::<&str>::new());
    assert_eq!(names(Class::Exit), EXITS.map(|(name, _)| name));
    assert_eq!(names(Class::Helper), HELPERS);

    // Random encodings have no other forms.
    let mut random = Random::fixed(0xCE2505);
    for encoding in wide_encodings(&mut random, 128) {
        let kind = encoding.kind(CODE + 2, 0, CortexMVariant::CortexM4);
        assert!(
            kind == Kind::Exit(Exit::Undefined) || forms.contains_key(&form(&kind)),
            "{encoding:x?} {kind:?}"
        );
    }
}
