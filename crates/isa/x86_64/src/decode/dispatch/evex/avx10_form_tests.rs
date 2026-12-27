//! Forms of the AVX10.2 dot products and minimum/maximum instructions.
//!
//! These instructions have no handler. Each legal form has to run its lifted
//! operations, and any other value of a prefix field raises #UD.

use std::sync::Arc;

use rax_core::error::Error;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::cpu::X86_64Vcpu;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;

/// The fields of an EVEX prefix that select a form.
#[derive(Clone, Copy, Debug)]
struct Form {
    map: u8,
    opcode: u8,
    pp: u8,
    w: bool,
    zeroing: bool,
    length: u8,
    b: bool,
    mask: u8,
    is_memory: bool,
}

impl Form {
    fn encoding(self, immediate: u8) -> Vec<u8> {
        // RAX, RBX and XMM0 to XMM7 are the operands, with XMM1 in vvvv.
        let mut code = vec![
            0x62,
            0xF0 | self.map,
            u8::from(self.w) << 7 | 0x74 | self.pp,
            u8::from(self.zeroing) << 7
                | self.length << 5
                | u8::from(self.b) << 4
                | 0x08
                | self.mask,
            self.opcode,
            if self.is_memory { 0x03 } else { 0xC3 },
        ];
        if self.map == 3 {
            code.push(immediate);
        }
        code
    }

    /// Whether the AVX10.2 specification defines the form. VMINMAXBF16, with the
    /// prefix F2, is left out. RAX has none of the AVX10.2 BF16 instructions.
    fn is_defined(self) -> bool {
        // Zeroing needs an opmask.
        if self.zeroing && self.mask == 0 {
            return false;
        }
        match (self.map, self.opcode) {
            // VPDPBUSD and VPDPBUSDS have the prefix 66, and VPDPWSUD, VPDPWUSD
            // and VPDPWUUD have no form with F2. Bit b is the broadcast.
            (2, _) => {
                let has_operation = !(matches!(self.opcode, 0xD2 | 0xD3) && self.pp == 3);
                has_operation && !self.w && self.length != 3 && (self.is_memory || !self.b)
            }
            // The types are PH, PS and PD. Bit b of a register form is {sae}, which
            // implies 512 bits.
            (3, 0x52) => {
                let has_type = self.pp == 1 || self.pp == 0 && !self.w;
                let suppresses = self.b && !self.is_memory;
                has_type && (suppresses || self.length != 3)
            }
            // The scalar forms are SH, SS and SD. They ignore the length.
            _ => {
                let has_type = self.pp == 1 || self.pp == 0 && !self.w;
                has_type && !(self.b && self.is_memory)
            }
        }
    }
}

fn forms() -> Vec<Form> {
    let mut forms = Vec::new();
    for (map, opcode) in [
        (2, 0x50),
        (2, 0x51),
        (2, 0xD2),
        (2, 0xD3),
        (3, 0x52),
        (3, 0x53),
    ] {
        for fields in 0..256_u16 {
            let bit = |index: u16| fields >> index & 1 != 0;
            forms.push(Form {
                map,
                opcode,
                pp: (fields & 3) as u8,
                w: bit(2),
                zeroing: bit(3),
                length: (fields >> 4 & 3) as u8,
                b: bit(6),
                mask: 1,
                is_memory: bit(7),
            });
        }
    }
    let unmasked: Vec<Form> = forms.iter().map(|form| Form { mask: 0, ..*form }).collect();
    forms.extend(unmasked);
    // VPDPBUSD and VPDPBUSDS belong to AVX512_VNNI and have a handler.
    forms.retain(|form| !(matches!(form.opcode, 0x50 | 0x51) && form.pp == 1));
    forms
}

fn vcpu(is_64_bit: bool, code: &[u8]) -> X86_64Vcpu {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    memory.write_slice(code, GuestAddress(CODE)).unwrap();
    let mut vcpu = X86_64Vcpu::new(0, memory);
    vcpu.regs.rip = CODE;
    vcpu.regs.rflags = 0x2;
    vcpu.regs.rbx = DATA;
    vcpu.regs.k[1] = 1;
    // Real mode has no EVEX prefix.
    vcpu.sregs.cr0 |= 1;
    vcpu.sregs.cs.db = !is_64_bit;
    vcpu.sregs.cs.l = is_64_bit;
    if is_64_bit {
        vcpu.sregs.efer = 1 << 10;
    }
    vcpu.set_avx10_media_enabled(true);
    vcpu.set_avx10_vminmax_enabled(true);
    vcpu
}

/// Whether the instruction completes. Any other result than #UD fails the test.
fn completes(is_64_bit: bool, code: &[u8]) -> bool {
    let mut vcpu = vcpu(is_64_bit, code);
    match vcpu.step() {
        Ok(None) => {
            assert_eq!(vcpu.regs.rip, CODE + code.len() as u64, "{code:02X?}");
            true
        }
        // There is no interrupt table for the exception.
        Err(error @ Error::Emulator(_)) if format!("{error:?}").contains("IDT entry 6") => false,
        Err(Error::InvalidInstruction { .. }) => false,
        other => panic!("{code:02X?}: {other:?}"),
    }
}

#[test]
fn every_form_without_a_handler_runs_its_operations_or_raises_ud() {
    let mut counts = [0_usize; 2];
    for is_64_bit in [true, false] {
        for form in forms() {
            let code = form.encoding(0);
            let completed = completes(is_64_bit, &code);
            assert_eq!(completed, form.is_defined(), "{form:?} {code:02X?}");
            counts[usize::from(completed)] += 1;
        }
    }
    println!(
        "[avx10-forms] undefined={} defined={}",
        counts[0], counts[1]
    );
    assert!(counts[0] > 0 && counts[1] > 0);
}

#[test]
fn every_control_of_a_minimum_or_maximum_selects_an_operation() {
    for form in forms() {
        if form.map == 3 && form.is_defined() && form.length == 0 && form.mask == 0 {
            for control in 0..=0xFF {
                let code = form.encoding(control);
                assert!(completes(true, &code), "{form:?} {code:02X?}");
            }
        }
    }
}
