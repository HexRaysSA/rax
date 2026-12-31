//! Operands of a ModR/M byte apart from the bytes of their instruction.
//!
//! An [`Operand`] is all that an instruction needs to know about its encoding.
//! The interpreter parses it in front of the instruction, and native code keeps
//! it for the instructions that a function of the runtime completes.

use rax_core::error::Result;

use super::ModrmAddressSize;
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::linear::is_canonical_range;

/// ModRM.rm with its extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operand {
    Register(u8),
    Memory(MemoryOperand),
}

/// What the other parts of an address are added to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Zero,
    Register(u8),
    /// The address of the instruction itself.
    Instruction,
}

/// Address of a memory operand. Its registers have the values in front of the
/// instruction when [`Self::linear_address`] reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryOperand {
    base: Base,
    /// Index register and the logarithm of its scale.
    index: Option<(u8, u8)>,
    displacement: i64,
    /// Size of the effective address in bytes.
    address_size: u8,
    segment_override: Option<u8>,
    defaults_to_ss: bool,
}

impl MemoryOperand {
    /// An operand at the address in `register`, as MONITOR has it. Its default
    /// segment is DS for every register.
    pub(crate) fn at_register(vcpu: &X86_64Vcpu, ctx: &InsnContext, register: u8) -> Self {
        Self {
            base: Base::Register(register),
            index: None,
            displacement: 0,
            address_size: vcpu.modrm_address_size(ctx).bytes(),
            segment_override: ctx.segment_override,
            defaults_to_ss: false,
        }
    }

    /// Whether a noncanonical address raises #SS(0) instead of #GP(0).
    pub(crate) fn is_in_stack_segment(&self) -> bool {
        match self.segment_override {
            Some(prefix) => prefix == 0x36,
            None => self.defaults_to_ss,
        }
    }

    /// The linear address of the first byte. RIP is that of the instruction.
    pub(crate) fn linear_address(&self, vcpu: &X86_64Vcpu) -> u64 {
        let mut offset = match self.base {
            Base::Zero => 0,
            Base::Register(register) => vcpu.get_reg(register, self.address_size),
            Base::Instruction => vcpu.regs.rip,
        };
        if let Some((register, shift)) = self.index {
            let index = vcpu.get_reg(register, self.address_size);
            offset = offset.wrapping_add(index << shift);
        }
        offset = offset.wrapping_add_signed(self.displacement);
        offset &= u64::MAX >> (64 - 8 * u32::from(self.address_size));
        let segment =
            vcpu.get_segment_base_with_default(self.segment_override, self.defaults_to_ss);
        vcpu.segment_linear(segment, offset)
    }
}

impl X86_64Vcpu {
    /// Address of `size` bytes at `operand`, which have to be canonical in 64-bit
    /// code. Otherwise the guest receives #SS(0) or #GP(0) and the result is
    /// `None`.
    pub(crate) fn canonical_address(
        &mut self,
        operand: &MemoryOperand,
        size: u64,
    ) -> Result<Option<u64>> {
        let address = operand.linear_address(self);
        if self.sregs.cs.l && !is_canonical_range(address, size) {
            let vector = if operand.is_in_stack_segment() {
                12
            } else {
                13
            };
            self.inject_exception(vector, Some(0))?;
            return Ok(None);
        }
        Ok(Some(address))
    }
}

impl ModrmAddressSize {
    fn bytes(self) -> u8 {
        match self {
            Self::Addr16 => 2,
            Self::Addr32 => 4,
            Self::Addr64 => 8,
        }
    }
}

/// Base and index of the 16-bit addresses by ModRM.rm (Intel SDM Vol. 2A,
/// Table 2-1), as register numbers.
const ADDRESSES_16: [(u8, Option<u8>); 8] = [
    (3, Some(6)),
    (3, Some(7)),
    (5, Some(6)),
    (5, Some(7)),
    (6, None),
    (7, None),
    (5, None),
    (3, None),
];

impl InsnContext {
    /// Consume ModRM, SIB and the displacement of an instruction with general
    /// registers and without a VEX prefix. Returns ModRM.reg with its extensions,
    /// and the operand of ModRM.rm.
    pub(crate) fn parse_modrm(&mut self, vcpu: &X86_64Vcpu) -> Result<(u8, Operand)> {
        let modrm = self.consume_u8()?;
        let register_extension = if self.evex.is_some() {
            self.evex_dest_reg()
        } else {
            self.any_rex_r()
        };
        let register = ((modrm >> 3) & 7) | register_extension;
        if modrm >> 6 == 3 {
            let operand = Operand::Register((modrm & 7) | self.base_extension());
            return Ok((register, operand));
        }
        let address_size = vcpu.modrm_address_size(self);
        let mut operand = MemoryOperand {
            base: Base::Zero,
            index: None,
            displacement: 0,
            address_size: address_size.bytes(),
            segment_override: self.segment_override,
            defaults_to_ss: false,
        };
        if address_size == ModrmAddressSize::Addr16 {
            self.parse_16_bit_address(modrm, &mut operand)?;
        } else {
            self.parse_address(modrm, &mut operand, vcpu.sregs.cs.l)?;
        }
        Ok((register, Operand::Memory(operand)))
    }

    fn parse_16_bit_address(&mut self, modrm: u8, operand: &mut MemoryOperand) -> Result<()> {
        let (mode, rm) = (modrm >> 6, modrm & 7);
        if mode == 0 && rm == 6 {
            operand.displacement = i64::from(self.consume_u16()?);
            return Ok(());
        }
        let (base, index) = ADDRESSES_16[usize::from(rm)];
        operand.base = Base::Register(base);
        operand.index = index.map(|index| (index, 0));
        operand.defaults_to_ss = base == 5;
        operand.displacement = match mode {
            0 => 0,
            1 => i64::from(self.consume_u8()? as i8),
            _ => i64::from(self.consume_u16()? as i16),
        };
        Ok(())
    }

    fn parse_address(
        &mut self,
        modrm: u8,
        operand: &mut MemoryOperand,
        is_64_bit_code: bool,
    ) -> Result<()> {
        let (mode, rm) = (modrm >> 6, modrm & 7);
        // Neither the no-base form of SIB nor the form without SIB depends on
        // REX.B: only the three bits of the field select them.
        let base = if rm == 4 {
            let sib = self.consume_u8()?;
            let index = ((sib >> 3) & 7) | self.sib_index_extension();
            // Only without an extension does the number of RSP mean no index.
            operand.index = (index != 4).then_some((index, sib >> 6));
            sib & 7
        } else {
            rm
        };
        if mode == 0 && base == 5 {
            operand.displacement = i64::from(self.consume_u32()? as i32);
            if rm == 5 && is_64_bit_code {
                // Relative to the next instruction, which an immediate precedes.
                let next = self.cursor + self.rip_relative_offset;
                operand.displacement += next as i64;
                operand.base = Base::Instruction;
            }
            return Ok(());
        }
        let register = base | self.base_extension();
        operand.base = Base::Register(register);
        operand.defaults_to_ss = X86_64Vcpu::modrm_base_defaults_to_ss(register);
        operand.displacement = match mode {
            0 => 0,
            1 => i64::from(self.consume_u8()? as i8),
            _ => i64::from(self.consume_u32()? as i32),
        };
        Ok(())
    }

    /// Extension of ModRM.rm and SIB.base. APX uses EVEX.B4, not EVEX.X, also for
    /// registers.
    fn base_extension(&self) -> u8 {
        match self.evex {
            Some(evex) => u8::from(!evex.b) << 3 | u8::from(evex.b4) << 4,
            None => self.any_rex_b(),
        }
    }

    fn sib_index_extension(&self) -> u8 {
        if self.evex.is_some() {
            self.evex_index_reg()
        } else if self.rex2.is_some() {
            self.rex2_x()
        } else {
            self.rex.map_or(0, |rex| (rex & 2) << 2)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rax_state::x86_64::Registers;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use super::Operand;
    use crate::cpu::X86_64Vcpu;
    use crate::decode::Decoder;

    const RIP: u64 = 0xFFFF_FFFF_8000_1000;

    /// A CPU with a different value in every register and segment base. `mode`
    /// is the default address size in bits.
    fn cpu(mode: u8) -> X86_64Vcpu {
        let memory = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap();
        let mut cpu = X86_64Vcpu::new(0, Arc::new(memory));
        cpu.set_apx_enabled(true);
        cpu.regs = Registers {
            rip: if mode == 64 { RIP } else { RIP & 0xFFFF },
            rflags: 2,
            ..Registers::default()
        };
        for register in 0..32 {
            let value = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(u64::from(register) + 1);
            cpu.set_reg(register, value, 8);
        }
        cpu.sregs.cr0 |= 1;
        cpu.sregs.cs.l = mode == 64;
        cpu.sregs.cs.db = mode == 32;
        let bases = [
            0x1_0000,
            0x22_0000,
            0x333_0000,
            0xFFFF_F000,
            0x5_5000,
            0x66_6000,
        ];
        let sregs = &mut cpu.sregs;
        let segments = [
            &mut sregs.es,
            &mut sregs.cs,
            &mut sregs.ss,
            &mut sregs.ds,
            &mut sregs.fs,
            &mut sregs.gs,
        ];
        for (segment, base) in segments.into_iter().zip(bases) {
            segment.base = base;
        }
        cpu
    }

    /// The interpreter calculates the address of the other instructions while it
    /// decodes them. Both ways have to agree for every form.
    fn assert_equal_addresses(cpu: &X86_64Vcpu, instruction: &[u8]) {
        let mut bytes = [0; 15];
        bytes[..instruction.len()].copy_from_slice(instruction);
        let decode = || {
            let mut ctx =
                Decoder::decode_prefixes_with_fault(bytes, 15, false, cpu.sregs.cs.l, None)
                    .unwrap();
            if !ctx.rex2_m() {
                ctx.consume_u8().unwrap();
            }
            ctx
        };
        let mut ctx = decode();
        let start = ctx.cursor;
        let (register, operand) = ctx.parse_modrm(cpu).unwrap();

        let mut other = decode();
        let expected = cpu.decode_modrm(&mut other).unwrap();
        assert_eq!(register, expected.0, "{instruction:02x?}");
        assert_eq!(ctx.cursor, other.cursor, "{instruction:02x?}");
        match operand {
            Operand::Register(rm) => assert_eq!((rm, false), (expected.1, expected.2)),
            Operand::Memory(memory) => {
                let (address, _, stack) = cpu
                    .decode_modrm_addr_with_stack_segment(&other, start)
                    .unwrap();
                assert!(expected.2);
                let actual = (memory.linear_address(cpu), memory.is_in_stack_segment());
                assert_eq!(actual, (address, stack), "{instruction:02x?}");
            }
        }
    }

    #[test]
    fn operands_have_the_addresses_of_the_decoder() {
        let prefixes: [&[u8]; 8] = [
            &[],
            &[0x67],
            &[0x26],
            &[0x2E],
            &[0x36],
            &[0x3E],
            &[0x64],
            &[0x67, 0x65],
        ];
        let rex: [&[u8]; 6] = [&[], &[0x41], &[0x42], &[0x47], &[0xD5, 0x71], &[0xD5, 0x37]];
        for mode in [16, 32, 64] {
            let cpu = cpu(mode);
            for prefix in prefixes {
                for rex in &rex[..if mode == 64 { rex.len() } else { 1 }] {
                    for modrm in 0..=u8::MAX {
                        let has_sib = modrm & 7 == 4 && modrm < 0xC0;
                        for sib in (0..=u8::MAX).step_by(if has_sib { 1 } else { 256 }) {
                            let tail = [0x8B, modrm, sib, 0x84, 0xF3, 0x72, 0x91];
                            let instruction = [prefix, rex, &tail[..]].concat();
                            assert_equal_addresses(&cpu, &instruction);
                        }
                    }
                }
            }
        }
    }
}
