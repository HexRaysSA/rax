//! Rejections and callback arguments of vector and register-pair memory
//! lowering. `rax-isa-arm` runs the accepted forms end to end.

use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Address, ArchReg, ArmReg, FunctionId, MemWidth, VReg};
use crate::smir::ir::{FunctionBuilder, Terminator};
use crate::smir::lower::cross::aarch64_guest_to_x86_64_host::Aarch64X86_64Lowerer;
use crate::smir::lower::runtime::{Aarch64GuestRegs, ExecMem};
use crate::smir::lower::{LowerError, SmirLowerer};

const GUEST_PC: u64 = 0x1000;

fn x(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(index)))
}

fn v(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(index)))
}

fn load_pair(first: VReg, second: VReg, width: MemWidth) -> OpKind {
    OpKind::LoadPair {
        dst1: first,
        dst2: second,
        addr: Address::Direct(x(1)),
        width,
    }
}

fn store_pair(first: VReg, second: VReg, width: MemWidth) -> OpKind {
    OpKind::StorePair {
        src1: first,
        src2: second,
        addr: Address::Direct(x(1)),
        width,
    }
}

fn lower(kind: OpKind, fast_tlb: bool, pair_helpers: bool) -> Result<(ExecMem, usize), LowerError> {
    let mut builder = FunctionBuilder::new(FunctionId(0), GUEST_PC);
    builder.push_op(GUEST_PC, kind);
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_fast_tlb(fast_tlb);
    lowerer.set_atomic_pair_helpers(pair_helpers);
    let lowered = lowerer.lower_function(&builder.finish())?;
    let code = lowerer.finalize()?;
    let memory = ExecMem::new(&code).expect("executable memory");
    Ok((memory, lowered.entry_offset))
}

#[test]
fn pairs_without_a_checked_form_are_rejected() {
    for fast_tlb in [false, true] {
        for kind in [
            load_pair(v(2), v(2), MemWidth::B16),
            load_pair(v(2), x(3), MemWidth::B8),
            store_pair(x(2), v(3), MemWidth::B8),
            load_pair(v(2), v(3), MemWidth::B2),
            store_pair(v(2), v(3), MemWidth::B32),
        ] {
            let result = lower(kind.clone(), fast_tlb, true);
            assert!(result.is_err(), "{kind:?}, fast TLB {fast_tlb}");
        }
        // Two scalar callbacks could store one half before the other faults.
        for kind in [
            load_pair(v(2), v(3), MemWidth::B8),
            store_pair(v(2), v(3), MemWidth::B16),
        ] {
            let result = lower(kind.clone(), fast_tlb, false);
            assert!(result.is_err(), "{kind:?} without the pair callback");
        }
    }
}

/// Records its arguments in the state that it receives: X10 to X13.
unsafe extern "C" fn recording_callback(
    state: *mut Aarch64GuestRegs,
    address: u64,
    first: u32,
    second: u32,
    size: u32,
) -> u64 {
    // SAFETY: native code passes the live state that the test installed.
    let state = unsafe { &mut *state };
    state.x[10] = address;
    state.x[11] = first.into();
    state.x[12] = second.into();
    state.x[13] = size.into();
    // X9 selects whether the access is refused.
    state.x[9]
}

#[test]
fn a_pair_miss_passes_its_operands_and_exits_when_refused_or_missing() {
    for (width, size) in [(MemWidth::B4, 4), (MemWidth::B8, 8), (MemWidth::B16, 16)] {
        for fast_tlb in [false, true] {
            for is_load in [true, false] {
                let kind = if is_load {
                    load_pair(v(30), v(5), width)
                } else {
                    store_pair(v(30), v(5), width)
                };
                let (code, entry) = lower(kind, fast_tlb, true).unwrap();
                for (installed, accepted) in [(true, 1), (true, 0), (false, 0)] {
                    let mut state = Aarch64GuestRegs::default();
                    state.x[1] = 0x1234_5678_9abc_def0;
                    state.x[9] = accepted;
                    state.pc = 0x5555;
                    if installed {
                        let callback = recording_callback as *const () as u64;
                        if is_load {
                            state.vec_pair_load_fn = callback;
                        } else {
                            state.vec_pair_store_fn = callback;
                        }
                    }
                    code.run_aarch64(entry, &mut state);

                    let case = format!(
                        "{width:?}, load {is_load}, fast TLB {fast_tlb}, \
                         installed {installed}, accepted {accepted}"
                    );
                    if installed {
                        assert_eq!(state.x[10], 0x1234_5678_9abc_def0, "{case}: address");
                        assert_eq!(state.x[11..14], [30, 5, size], "{case}: operands");
                    }
                    let faulted = state.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT;
                    assert_eq!(faulted, accepted == 0, "{case}: exit reason");
                    if faulted {
                        assert_eq!(state.pc, GUEST_PC, "{case}: exit PC");
                    }
                }
            }
        }
    }
}
