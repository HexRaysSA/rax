//! REX2 in front of the vector instructions of map 0F.
//!
//! There the prefix means the same as REX, except that its bits R4, X4 and B4
//! select R16 to R31. An instruction ignores R4 and B4 for a vector register
//! (Intel APX specification, section 3.1.2.1). `D5 payload` and `REX 0F` have
//! the same length, so both forms have to leave the same state.

use super::*;
use crate::decode::forms::legacy::prefix_is_reserved;
use rax_model_x86_64::apx::{VectorFields, rex2_vector_fields};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const DATA: u64 = 0x1000;
const DATA_LENGTH: usize = 0x200;
/// Every instruction gets an address of its own, because the decoder keeps the
/// instructions that it knows.
const CODE: u64 = 0x1_0000;
const SLOT: u64 = 0x10;
const MEMORY_SIZE: usize = 0x80_0000;

/// Sum of the base and the index register is the operand.
const BASE: u64 = DATA + 0x40;
const INDEX: u64 = 0x40;
const RBX: u8 = 3;
const RCX: u8 = 1;
const RDI: u8 = 7;

struct Machine {
    memory: Arc<GuestMemoryMmap>,
    cpu: X86_64Vcpu,
    next: u64,
}

/// Registers, flags and operand memory behind an instruction, or its fault.
#[derive(Clone, Debug, PartialEq)]
struct State {
    fault: Option<String>,
    length: u64,
    general: [u64; 32],
    vectors: Vec<[u64; 2]>,
    mmx: [u64; 8],
    flags: u64,
    mxcsr: u32,
    data: Vec<u8>,
}

impl Machine {
    fn new() -> Self {
        let memory = Arc::new(
            GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), MEMORY_SIZE)]).unwrap(),
        );
        let mut cpu = X86_64Vcpu::new(0, memory.clone());
        cpu.sregs.efer = 1 << 10;
        cpu.sregs.cs.l = true;
        cpu.sregs.cr0 = 0x0005_0033;
        cpu.set_apx_enabled(true);
        cpu.set_sse4a_enabled(true);
        Self {
            memory,
            cpu,
            next: CODE,
        }
    }

    /// Run `insn`. R16 to R31 have the values of R0 to R15.
    fn run(&mut self, insn: &[u8]) -> State {
        let pc = self.next;
        self.next += SLOT;
        self.memory.write_slice(insn, GuestAddress(pc)).unwrap();
        let operand: Vec<u8> = (0..DATA_LENGTH).map(|n| (n * 37 + 11) as u8).collect();
        self.memory
            .write_slice(&operand, GuestAddress(DATA))
            .unwrap();

        let cpu = &mut self.cpu;
        for index in 0..16u8 {
            let value = match index & 7 {
                RBX => BASE,
                RCX => INDEX,
                // MASKMOVDQU stores there.
                RDI => DATA + 0x100,
                _ => 0x0123_4567_89AB_CDEF_u64.rotate_left(u32::from(index) * 4),
            };
            cpu.set_reg(index, value, 8);
            cpu.set_reg(index + 16, value, 8);
        }
        for (index, register) in cpu.regs.xmm.iter_mut().enumerate() {
            // Finite numbers in both formats.
            let number = (index as f32 * 1.25 - 3.0).to_bits();
            *register = [
                (index as f64 * 2.5 - 7.0).to_bits(),
                u64::from(number) << 32 | u64::from(number),
            ];
        }
        for (index, register) in cpu.regs.mm.iter_mut().enumerate() {
            *register = 0x0102_0304_F5F6_F7F8_u64.rotate_left(index as u32 * 8);
        }
        cpu.fpu = Default::default();
        cpu.mxcsr = 0x1F80;
        cpu.lazy_flags = Default::default();
        cpu.regs.rflags = 0x2;
        cpu.regs.rip = pc;

        // The address is the only part of an error that differs between slots.
        let address = format!("{pc:#x}");
        let fault = cpu
            .step()
            .err()
            .map(|error| format!("{error:#}").replace(&address, "PC"));
        cpu.materialize_flags();
        let mut data = vec![0; DATA_LENGTH];
        self.memory
            .read_slice(&mut data, GuestAddress(DATA))
            .unwrap();
        State {
            fault,
            length: cpu.regs.rip.wrapping_sub(pc),
            general: std::array::from_fn(|index| cpu.get_reg(index as u8, 8)),
            vectors: cpu.regs.xmm.to_vec(),
            mmx: cpu.regs.mm,
            flags: cpu.regs.rflags,
            mxcsr: cpu.mxcsr,
            data,
        }
    }
}

/// `opcode` behind `prefix` with REX and with REX2. `extensions` has the bits W,
/// R3, X3 and B3, and REX2 also has R4, X4 and B4.
fn forms(prefix: Option<u8>, extensions: u8, opcode: u8, operand: &[u8]) -> [Vec<u8>; 2] {
    let lead = prefix.as_slice();
    let immediate = [1, 2, 0, 0, 0];
    [
        [
            lead,
            &[0x40 | extensions, 0x0F, opcode],
            operand,
            &immediate,
        ],
        [
            lead,
            &[0xD5, 0xF0 | extensions, opcode],
            operand,
            &immediate,
        ],
    ]
    .map(|parts| parts.concat())
}

#[test]
fn rex2_reads_and_writes_the_registers_of_rex() {
    let mut machine = Machine::new();
    let mut executed = 0;
    for prefix in [None, Some(0x66), Some(0xF3), Some(0xF2)] {
        let repeat = prefix.filter(|&prefix| prefix != 0x66);
        for opcode in 0..=0xFF_u8 {
            let VectorFields { reg, rm } = rex2_vector_fields(opcode, repeat);
            if !(reg || rm) || prefix_is_reserved(1, opcode, prefix == Some(0x66), repeat) {
                continue;
            }
            // The first and the last register, and all instructions of a group.
            let is_group = matches!(opcode, 0x71..=0x73 | 0x78);
            let selected: &[u8] = if is_group {
                &[0, 1, 2, 3, 4, 5, 6, 7]
            } else {
                &[0, 6]
            };
            for extensions in [0, 7, 8, 15] {
                for &selected in selected {
                    let field = selected << 3;
                    // Register 2, and an address of RBX and RCX.
                    for operand in [&[0xC2 | field][..], &[0x04 | field, 0x0B]] {
                        let [rex, rex2] = forms(prefix, extensions, opcode, operand);
                        let expected = machine.run(&rex);
                        let mut found = machine.run(&rex2);
                        // R4 and B4 selected the other half of the registers.
                        let (low, high) = found.general.split_at_mut(16);
                        low.swap_with_slice(high);
                        assert_eq!(found, expected, "{rex2:02x?} instead of {rex:02x?}");
                        executed += usize::from(expected.fault.is_none());
                    }
                }
            }
        }
    }
    assert!(executed > 3000, "only {executed} instructions exist");
}

#[test]
fn rex2_vector_instructions_need_apx() {
    let mut machine = Machine::new();
    // ADDPS xmm1, xmm2.
    let add = [0xD5, 0x80, 0x58, 0xCA];
    assert_eq!(machine.run(&add).fault, None);
    machine.cpu.set_apx_enabled(false);
    let state = machine.run(&add);
    let fault = state.fault.expect("the instruction is undefined");
    assert!(fault.contains("IDT entry 6 not present"), "{fault}");
    assert_eq!(state.length, 0);
}

#[test]
fn rex2_does_not_reach_the_registers_of_evex() {
    let mut machine = Machine::new();
    machine.cpu.regs.zmm_ext = [[0x5A5A_5A5A_5A5A_5A5A; 8]; 16];
    // PADDQ xmm15, xmm9 with R4 and B4, which select XMM31 and XMM25 in EVEX.
    let state = machine.run(&[0x66, 0xD5, 0xD5, 0xD4, 0xF9]);
    assert_eq!(state.fault, None);
    let before = |index: u64| (index as f64 * 2.5 - 7.0).to_bits();
    assert_eq!(
        state.vectors[15][0],
        before(15).wrapping_add(before(9)),
        "{:x?}",
        state.vectors
    );
    let upper = machine.cpu.regs.zmm_ext;
    assert_eq!(upper, [[0x5A5A_5A5A_5A5A_5A5A; 8]; 16]);
}
