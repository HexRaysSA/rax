//! Exits that continue in another region.

use std::collections::{HashMap, HashSet};

use super::*;
use crate::SmirLowerer;
use crate::lower::X86VectorFrame;
use crate::lower::jit::host_supports_lahf_lm;
use rax_smir::abi::x86_64::X86_LINK_TARGET_AT_RBP;
use rax_smir::ir::X86InstructionBytes;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Condition, VecWidth};

const PC: u64 = 0x7_0000_1000;
const NEXT: u64 = 0x7_0000_2000;

/// Who transfers the vector registers of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vectors {
    /// The region has no vector operation.
    Unused,
    /// The code that enters the region, for all of them.
    Outside,
    /// The region, for those that it names.
    Frame,
}

#[derive(Clone, Copy, Debug)]
struct Region {
    chaining: bool,
    /// The region counts the instructions that it completes.
    counting: bool,
    vectors: Vectors,
}

const PLAIN: Region = Region {
    chaining: false,
    counting: false,
    vectors: Vectors::Unused,
};

fn gpr(index: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::gpr(index)))
}

fn xmm(index: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Xmm(index)))
}

impl Region {
    /// Every combination that the compiler of the regions can ask for.
    fn all() -> impl Iterator<Item = Self> {
        let vectors = [Vectors::Unused, Vectors::Outside, Vectors::Frame];
        [false, true].into_iter().flat_map(move |chaining| {
            [false, true].into_iter().flat_map(move |counting| {
                vectors.map(|vectors| Self {
                    chaining,
                    counting,
                    vectors,
                })
            })
        })
    }

    /// `DEC RCX`, which leaves at [`NEXT`] while RCX is not zero, and otherwise
    /// at its own address, as an instruction does that native code cannot
    /// complete. A region with vector registers copies XMM2 to XMM1 as well.
    fn lower(self) -> (Vec<u8>, usize) {
        let mut builder = FunctionBuilder::new(FunctionId(0), PC);
        let is_not_zero = builder.alloc_vreg();
        if self.vectors != Vectors::Unused {
            builder.push_op(
                PC,
                OpKind::VMov {
                    dst: xmm(1),
                    src: xmm(2),
                    width: VecWidth::V128,
                },
            );
        }
        builder.push_op(
            PC,
            OpKind::Dec {
                dst: gpr(1),
                src: gpr(1),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        builder.push_op(
            PC,
            OpKind::TestCondition {
                dst: is_not_zero,
                cond: Condition::Ne,
            },
        );
        let [next, own] = [NEXT, PC].map(|pc| builder.create_block(pc));
        builder.set_terminator(Terminator::CondBranch {
            cond: is_not_zero,
            true_target: next,
            false_target: own,
        });
        for exit in [next, own] {
            builder.switch_to_block(exit);
            builder.set_terminator(Terminator::Return { values: vec![] });
        }
        let mut function = builder.finish();
        function.attrs.x86_instruction_retirement = self.counting;
        let instruction = X86InstructionBytes::new(&[0x48, 0xFF, 0xC9]).expect("DEC RCX");
        function
            .x86_instruction_bytes
            .insert((function.entry, PC), instruction);
        let exits = HashMap::from([(next, NEXT), (own, PC)]);

        let mut lowerer = X86_64Lowerer::new();
        if self.vectors != Vectors::Unused {
            lowerer.set_native_vector_state_active(true);
            lowerer.set_sse_xmm16_vector_state(true);
            lowerer.set_preserve_vector_mem_helpers(true);
        }
        if self.vectors == Vectors::Frame {
            let is_scalar = |kind: &OpKind| !matches!(kind, OpKind::VMov { .. });
            let split_blocks = HashSet::new();
            let frame = X86VectorFrame::of(&function, &exits, &split_blocks, is_scalar, false);
            lowerer.set_vector_frame(frame);
        }
        lowerer.set_native_exits(exits);
        lowerer.set_native_chaining(self.chaining);
        let result = lowerer
            .lower_function(&function)
            .expect("lower DEC and its exits");
        assert!(result.relocations.is_empty());
        (lowerer.finalize().expect("finalize"), result.entry_offset)
    }

    /// Whether the exit to [`NEXT`] looks for the next region itself. The lowerer
    /// ignores a request to chain on a host without LAHF.
    fn has_links(self) -> bool {
        let is_open = match self.vectors {
            Vectors::Unused => true,
            Vectors::Outside => false,
            // On Windows, the code that enters the region does it for this one, too.
            Vectors::Frame => cfg!(not(windows)),
        };
        host_supports_lahf_lm() && self.chaining && self.counting && is_open
    }
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[test]
fn only_an_exit_behind_an_instruction_continues_in_the_next_region() {
    use crate::admission::{ExecMem, GuestRegs, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_XMM16};
    use rax_smir::abi::x86_64::{X86_CHAIN_ENTRIES, X86ChainEntry, x86_chain_slot};

    // mov eax, 77; ret
    let next = ExecMem::new(&[0xB8, 77, 0, 0, 0, 0xC3]).expect("executable memory");
    let mut table = vec![X86ChainEntry::EMPTY; X86_CHAIN_ENTRIES];
    for guest_pc in [PC, NEXT] {
        table[x86_chain_slot(guest_pc)] = next
            .chain_entry(guest_pc, 0, None, X86_VECTOR_STATE_INACTIVE)
            .expect("an entry");
    }
    let quiet = 0u64;
    for region in Region::all() {
        // Every vector register of this host is in the state, or none.
        if cfg!(windows) && region.vectors == Vectors::Frame {
            continue;
        }
        let (code, entry) = region.lower();
        let exec = ExecMem::new(&code).expect("executable memory");
        for (rcx, exit_pc) in [(2, NEXT), (1, PC)] {
            let what = format!("{region:?} rcx={rcx}");
            let mut state = GuestRegs {
                chain_table: table.as_ptr() as u64,
                chain_limit: 100,
                chain_stop: &quiet as *const u64 as u64,
                mxcsr: 0x1F80,
                vector_active: if region.vectors == Vectors::Outside {
                    X86_VECTOR_STATE_XMM16
                } else {
                    X86_VECTOR_STATE_INACTIVE
                },
                ..GuestRegs::default()
            };
            state.gpr[1] = rcx;
            for register in 0..16 {
                state.zmm[register][..2].fill(register as u64);
            }
            let mut vectors = state.zmm;
            if region.vectors != Vectors::Unused {
                vectors[1] = vectors[2];
            }
            exec.run(entry, &mut state);

            // The trampoline stores the vector registers that it has loaded, so
            // no other region can follow.
            let is_open = region.vectors != Vectors::Outside;
            let continues = region.chaining && is_open && exit_pc == NEXT;
            let rax = if continues { 77 } else { 0 };
            assert_eq!(state.gpr[0], rax, "{what}");
            assert_eq!(state.gpr[1], rcx - 1, "{what}");
            // A linked exit writes no address that the next region replaces.
            let is_replaced = continues && region.has_links();
            let exit_pc = if is_replaced { 0 } else { exit_pc };
            assert_eq!(state.exit_pc, exit_pc, "{what}");
            assert_eq!(state.retired_count, u64::from(region.counting), "{what}");
            assert_eq!(state.zmm, vectors, "{what}");
        }
    }
}

#[test]
fn a_region_without_chaining_returns_to_its_caller() {
    // jmp [rsp + 24]
    const CONTINUE: [u8; 4] = [0xFF, 0x64, 0x24, 0x18];
    let (code, _) = PLAIN.lower();
    assert!(!code.windows(4).any(|window| window == CONTINUE));
}

/// The exit to [`NEXT`] leads to the code of the next region, and the other one to
/// the run loop.
#[test]
fn a_counting_region_jumps_to_the_next_one() {
    // jmp [rbp + target]
    let jump = [0xFF, 0x65, X86_LINK_TARGET_AT_RBP as u8];
    for region in Region::all() {
        let (code, _) = region.lower();
        let jumps = code.windows(3).filter(|window| *window == jump).count();
        assert_eq!(jumps, usize::from(region.has_links()), "{region:?}");
    }
}

/// The frame of a region without floating-point operations has one register to
/// load and another one to store, and leaves MXCSR alone.
#[cfg(not(windows))]
#[test]
fn a_vector_frame_has_only_the_registers_of_the_region() {
    let transfers = |vectors| {
        let region = Region { vectors, ..PLAIN };
        let (code, _) = region.lower();
        // movdqu xmm1 or xmm2 with [rax + disp32]
        let count = |opcode: u8, register: usize| {
            let bytes = [0xF3, 0x0F, opcode, 0x80 | (register as u8) << 3];
            code.windows(4).filter(|window| *window == bytes).count()
        };
        let loads: [usize; 8] = std::array::from_fn(|register| count(0x6F, register));
        let stores: [usize; 8] = std::array::from_fn(|register| count(0x7F, register));
        let mxcsr = code.windows(2).any(|window| window == [0x0F, 0xAE]);
        (loads, stores, mxcsr)
    };
    assert_eq!(transfers(Vectors::Unused), ([0; 8], [0; 8], false));
    let loads = [0, 1, 1, 0, 0, 0, 0, 0];
    // Both exits share the end of the region.
    let stores = [0, 1, 0, 0, 0, 0, 0, 0];
    assert_eq!(transfers(Vectors::Frame), (loads, stores, false));
}
