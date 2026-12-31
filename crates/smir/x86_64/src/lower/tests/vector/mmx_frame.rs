//! Regions that load and store the MMX registers themselves.

use super::mmx_helpers::mm_state_encoding;
use super::*;
use rax_smir::ir::ops::OpKind;

const EMMS: [u8; 2] = [0x0F, 0x77];

/// Code of `DEC RCX` in a region of its own.
fn lower(has_frame: bool) -> (Vec<u8>, usize) {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    builder.push_op(
        0x1000,
        OpKind::Dec {
            dst: rcx,
            src: rcx,
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mmx_frame(has_frame);
    let lowered = lowerer.lower_function(&builder.finish()).expect("DEC RCX");
    assert!(lowered.relocations.is_empty());
    (lowerer.finalize().expect("finalize"), lowered.entry_offset)
}

fn count(code: &[u8], encoding: &[u8]) -> usize {
    code.windows(encoding.len())
        .filter(|window| *window == encoding)
        .count()
}

#[test]
fn a_frame_transfers_all_mmx_registers_and_leaves_the_x87_stack_empty() {
    let (plain, _) = lower(false);
    let (framed, _) = lower(true);
    for index in 0..8 {
        for is_store in [false, true] {
            let transfer = mm_state_encoding(index, PhysReg::Rax, is_store);
            assert_eq!(count(&plain, &transfer), 0, "MM{index}");
            assert_eq!(count(&framed, &transfer), 1, "MM{index}");
        }
    }
    assert_eq!(count(&plain, &EMMS), 0);
    assert_eq!(count(&framed, &EMMS), 1);
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[test]
fn a_frame_changes_no_other_register() {
    use crate::admission::{ExecMem, GuestRegs};

    let (code, entry) = lower(true);
    let exec = ExecMem::new(&code).expect("executable memory");
    let mut state = GuestRegs::default();
    for (index, value) in state.gpr.iter_mut().enumerate() {
        *value = 0xA500_0000_0000_0000 | index as u64;
    }
    for (index, value) in state.mm.iter_mut().enumerate() {
        *value = 0x7F00_0000_0000_0000 | index as u64;
    }
    let (mut general, mmx) = (state.gpr, state.mm);
    exec.run(entry, &mut state);
    general[1] -= 1;
    assert_eq!(state.gpr, general);
    assert_eq!(state.mm, mmx);
    // The host can compute with its x87 stack again.
    assert_eq!(
        std::hint::black_box(3.0f64).sqrt().to_bits(),
        3.0f64.sqrt().to_bits()
    );
}
