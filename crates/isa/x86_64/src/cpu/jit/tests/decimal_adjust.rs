//! `DAA`, `DAS`, `AAA` and `AAS` in 32-bit and 16-bit regions.

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::*;
use crate::flags::bits;

const ADJUSTMENTS: [(&str, u8); 4] = [("daa", 0x27), ("das", 0x2F), ("aaa", 0x37), ("aas", 0x3F)];

/// The flags that the instructions read, DF and AC, which they keep, and the
/// other status flags.
const FLAGS: [u64; 6] = [
    0,
    bits::CF,
    bits::AF,
    bits::CF | bits::AF,
    bits::DF | bits::AF | bits::OF | bits::SF,
    bits::DF | bits::AC | bits::CF | bits::ZF | bits::PF,
];

fn compare_all_operands(mode: Mode) {
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    for (what, opcode) in ADJUSTMENTS {
        let code = [opcode, 0xF4];
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let entry = native.cpu.regs.rip;
        let region = native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .expect("region with an adjustment");
        assert_eq!(region.profile.class_at(pc), Some(InsnClass::Native));

        for al in 0..=0xFFu64 {
            for ah in [0, 1, 0x7F, 0xFF] {
                for flags in FLAGS {
                    let rax = 0xA5A5_0000 | ah << 8 | al;
                    for machine in [&mut native, &mut direct] {
                        machine.reset_cpu();
                        machine.cpu.regs.rip = entry;
                        machine.cpu.regs.rax = rax;
                        machine.cpu.regs.rflags = 0x202 | flags;
                    }
                    native.cpu.jit_run_region(&region);
                    assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                    native.cpu.materialize_flags();
                    direct.cpu.materialize_flags();
                    assert_eq!(
                        format!("{:x?}", native.cpu.regs),
                        format!("{:x?}", direct.cpu.regs),
                        "{what} eax={rax:#x} flags={flags:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn adjustments_of_32_bit_code_match_the_interpreter() {
    compare_all_operands(Mode::Protected32);
}

#[test]
fn adjustments_of_16_bit_code_match_the_interpreter() {
    compare_all_operands(Mode::Real16);
}
