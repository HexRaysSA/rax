//! VEX gather instruction implementation for x86_64 emulator.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};

impl X86_64Vcpu {
    pub(crate) fn execute_vex_gather(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vex_w: u8,
        vvvv: u8,
        opcode: u8,
    ) -> Result<Option<VcpuExit>> {
        let modrm = ctx.peek_u8()?;
        // VSIB addresses have 32 or 64 bits (Intel SDM Vol. 2, 2.3.12).
        let address_16 = !self.sregs.cs.l && self.sregs.cs.db == ctx.address_size_override;
        if (modrm >> 6) == 3 || (modrm & 0x07) != 4 || address_16 {
            return self.inject_undefined_instruction();
        }

        let (dst_reg, index_reg, base_addr, scale, segment_base) = self.decode_vsib(ctx)?;
        let mask_reg = vvvv as usize;
        if dst_reg == index_reg || dst_reg == mask_reg || index_reg == mask_reg {
            return self.inject_undefined_instruction();
        }
        // 32-bit addressing outside 64-bit mode (as for EVEX VSIB) or with
        // 67h; the effective address is truncated before the segment base is
        // added, and the linear address wraps at 4 GiB outside 64-bit mode.
        let addr32 = !self.sregs.cs.l || ctx.address_size_override;
        let effective_addr = |vcpu: &Self, base: u64, offset: i64| {
            let addr = (base as i64).wrapping_add(offset);
            let effective = if addr32 {
                addr as u32 as u64
            } else {
                addr as u64
            };
            vcpu.segment_linear(segment_base, effective)
        };

        let index_size = match opcode {
            0x90 | 0x92 => 4,
            0x91 | 0x93 => 8,
            _ => unreachable!(),
        };
        let data_size = if vex_w == 0 { 4 } else { 8 };
        let vector_length = if vex_l == 0 { 16 } else { 32 };
        let elem_count = vector_length / index_size.max(data_size);

        // Elements of the registers without an index are zero.
        let indices = self.read_elements(index_reg, index_size, elem_count);
        let mut dest = self.read_elements(dst_reg, data_size, elem_count);
        let mut mask = self
            .read_elements(mask_reg, data_size, elem_count)
            .map(|element| if element < 0 { -1 } else { 0 });
        let mut fault = None;
        for i in 0..elem_count {
            if mask[i] != 0 {
                let addr = effective_addr(self, base_addr, indices[i].wrapping_mul(scale));
                // "This instruction does not perform AC checks" (the same page).
                match self.read_mem_part(addr, data_size as u8) {
                    Ok(value) => dest[i] = value as i64,
                    Err(error) => {
                        fault = Some(error);
                        break;
                    }
                }
            }
            mask[i] = 0;
        }
        // A fault keeps the elements in front of it and clears their mask, so that
        // the instruction continues with the others (Intel SDM Vol. 2C, VGATHERDPD).
        self.write_elements(dst_reg, data_size, &dest);
        self.write_elements(mask_reg, data_size, &mask);
        if let Some(error) = fault {
            return Err(error);
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// The VSIB operand: destination and index registers, base plus
    /// displacement, scale, and the segment base (FS/GS or an override; SS
    /// for an ESP/EBP base and DS otherwise outside 64-bit mode).
    fn decode_vsib(&self, ctx: &mut InsnContext) -> Result<(usize, usize, u64, i64, u64)> {
        let modrm = ctx.consume_u8()?;
        let mod_bits = modrm >> 6;
        if mod_bits == 3 {
            unreachable!("caller rejects register VSIB operands");
        }
        let reg = ((modrm >> 3) & 0x07) | ctx.rex_r();
        let rm_field = modrm & 0x07;
        if rm_field != 4 {
            unreachable!("caller rejects non-SIB VSIB operands");
        }

        let sib = ctx.consume_u8()?;
        let scale = 1i64 << (sib >> 6);
        let index = ((sib >> 3) & 0x07) | (ctx.rex.map_or(0, |r| (r & 0x02) << 2));
        let base_reg = (sib & 0x07) | ctx.rex_b();
        let base_size = if !self.sregs.cs.l || ctx.address_size_override {
            4
        } else {
            8
        };
        let no_base = mod_bits == 0 && sib & 0x07 == 5;
        let segment_base = match ctx.segment_override {
            Some(_) => self.get_segment_base(ctx.segment_override),
            None if !self.sregs.cs.l && !no_base && matches!(sib & 0x07, 4 | 5) => {
                self.sregs.ss.base
            }
            None => self.get_segment_base(None),
        };

        let mut base = if no_base {
            0
        } else {
            self.get_reg(base_reg, base_size) as i64
        };

        match mod_bits {
            0 => {
                if no_base {
                    let disp = ctx.consume_u32()? as i32 as i64;
                    base = base.wrapping_add(disp);
                }
            }
            1 => {
                let disp = ctx.consume_u8()? as i8 as i64;
                base = base.wrapping_add(disp);
            }
            2 => {
                let disp = ctx.consume_u32()? as i32 as i64;
                base = base.wrapping_add(disp);
            }
            _ => {}
        }

        Ok((
            reg as usize,
            index as usize,
            base as u64,
            scale,
            segment_base,
        ))
    }

    /// The first `count` elements of 4 or 8 bytes, sign-extended. The others are
    /// zero.
    fn read_elements(&self, register: usize, element_bytes: usize, count: usize) -> [i64; 8] {
        let words = self.ymm_words(register);
        let mut elements = [0; 8];
        for (index, element) in elements[..count].iter_mut().enumerate() {
            *element = if element_bytes == 4 {
                i64::from((words[index / 2] >> (index % 2 * 32)) as i32)
            } else {
                words[index] as i64
            };
        }
        elements
    }

    /// Replace the register by `elements`, truncated to 4 or 8 bytes, and clear
    /// it above 256 bits.
    fn write_elements(&mut self, register: usize, element_bytes: usize, elements: &[i64; 8]) {
        let mut words = [0; 4];
        for (index, word) in words.iter_mut().enumerate() {
            *word = if element_bytes == 4 {
                let [low, high] = [elements[index * 2], elements[index * 2 + 1]];
                u64::from(low as u32) | u64::from(high as u32) << 32
            } else {
                elements[index] as u64
            };
        }
        self.regs.xmm[register] = [words[0], words[1]];
        self.regs.ymm_high[register] = [words[2], words[3]];
        self.regs.zmm_high[register] = [0; 4];
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    use crate::cpu::X86_64Vcpu;

    const CODE: u64 = 0x1000;
    /// End of the memory.
    const END: u64 = 0x1_0000;
    const DESTINATION: usize = 1;
    const INDEX: usize = 2;
    const MASK: usize = 3;

    /// `VPGATHER destination, [rbx + index], mask`.
    fn gather(opcode: u8, wide: bool, long: bool, registers: [usize; 3]) -> [u8; 6] {
        let [destination, index, mask] = registers.map(|register| register as u8);
        let fields = u8::from(wide) << 7 | (!mask & 0xF) << 3 | u8::from(long) << 2 | 1;
        let modrm = destination << 3 | 4;
        [0xC4, 0xE2, fields, opcode, modrm, index << 3 | 3]
    }

    fn cpu(insn: &[u8]) -> X86_64Vcpu {
        let memory = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), END as usize)]);
        let memory = Arc::new(memory.unwrap());
        memory.write_slice(insn, GuestAddress(CODE)).unwrap();
        for address in (END - 0x40..END).step_by(8) {
            let value = 0x0101_0101_0101_0101 * (address & 0xFF);
            memory.write_obj(value, GuestAddress(address)).unwrap();
        }
        let mut cpu = X86_64Vcpu::new(0, memory);
        cpu.sregs.efer = 1 << 10;
        cpu.sregs.cs.l = true;
        cpu.sregs.cs.db = false;
        cpu.regs.rip = CODE;
        cpu.regs.rbx = END - 0x40;
        for register in [DESTINATION, INDEX, MASK] {
            cpu.regs.zmm_high[register] = [0xD5D5_D5D5_D5D5_D5D5; 4];
        }
        cpu
    }

    /// The encodings of all gathers with the bytes of an index and of an element.
    fn gathers(registers: [usize; 3]) -> impl Iterator<Item = ([u8; 6], usize, usize)> {
        (0..16u8).map(move |choice| {
            let [wide, long] = [choice & 4 != 0, choice & 8 != 0];
            let opcode = 0x90 | choice & 3;
            let index_bytes = if opcode & 1 == 0 { 4 } else { 8 };
            let element_bytes = if wide { 8 } else { 4 };
            let insn = gather(opcode, wide, long, registers);
            (insn, index_bytes, element_bytes)
        })
    }

    fn set_register(cpu: &mut X86_64Vcpu, register: usize, bytes: [u8; 32]) {
        let word = |index: usize| u64::from_le_bytes(bytes[index * 8..][..8].try_into().unwrap());
        cpu.regs.xmm[register] = [word(0), word(1)];
        cpu.regs.ymm_high[register] = [word(2), word(3)];
    }

    fn register(cpu: &X86_64Vcpu, register: usize) -> [u8; 64] {
        let mut bytes = [0; 64];
        let words = cpu.regs.xmm[register]
            .into_iter()
            .chain(cpu.regs.ymm_high[register])
            .chain(cpu.regs.zmm_high[register]);
        for (bytes, word) in bytes.chunks_exact_mut(8).zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Intel SDM Vol. 2C, VGATHERDPD: "If any pair of the index, mask, or
    /// destination registers are the same, this instruction results a #UD fault."
    #[test]
    fn a_gather_needs_three_different_registers() {
        for registers in [[1, 1, 3], [1, 2, 1], [1, 3, 3], [2, 2, 2]] {
            for (insn, ..) in gathers(registers) {
                let mut cpu = cpu(&insn);
                let error = cpu.step().expect_err("the registers are the same");
                let error = error.to_string();
                assert!(error.contains("IDT entry 6 "), "{insn:02x?}: {error}");
                assert_eq!(cpu.regs.rip, CODE, "{insn:02x?}");
            }
        }
    }

    /// Intel SDM Vol. 2C, VGATHERDPD: "those elements that have been gathered are
    /// placed into the destination register and have their mask bits set to zero."
    /// According to the operation of the instruction, the other elements of the
    /// mask are extended from their sign bit.
    #[test]
    fn a_fault_keeps_the_elements_in_front_of_it() {
        for (insn, index_bytes, element_bytes) in gathers([DESTINATION, INDEX, MASK]) {
            let vector = if insn[2] & 4 != 0 { 32 } else { 16 };
            let elements = vector / index_bytes.max(element_bytes);
            for faulting in 0..=elements {
                let mut cpu = cpu(&insn);
                let mut index = [0; 32];
                let mut mask = [0; 32];
                let mut expected = [0; 64];
                let mut expected_mask = [0; 64];
                for element in 0..elements {
                    let is_present = element != faulting;
                    let offset = if is_present { element * 8 } else { 0x40 };
                    index[element * index_bytes] = offset as u8;
                    // The mask leaves out element 1, which cannot fault then.
                    let selected = element != 1;
                    let range = element * element_bytes..(element + 1) * element_bytes;
                    mask[range.end - 1] = if selected { 0x80 } else { 0x7F };
                    let is_done = element < faulting || faulting == 1;
                    expected[range.clone()].fill(match (selected, is_done) {
                        (true, true) => (0xC0 + element * 8) as u8,
                        _ => 0xEE,
                    });
                    let remains = selected && !is_done;
                    expected_mask[range].fill(if remains { 0xFF } else { 0 });
                }
                set_register(&mut cpu, DESTINATION, [0xEE; 32]);
                set_register(&mut cpu, INDEX, index);
                set_register(&mut cpu, MASK, mask);

                let result = cpu.step();

                let faults = faulting != 1 && faulting < elements;
                let text = format!("{insn:02x?}, fault at element {faulting}");
                assert_eq!(result.is_err(), faults, "{text}: {result:?}");
                assert_eq!(register(&cpu, DESTINATION), expected, "{text}");
                assert_eq!(register(&cpu, MASK), expected_mask, "{text}");
                let length = if faults { 0 } else { insn.len() as u64 };
                assert_eq!(cpu.regs.rip, CODE + length, "{text}");
            }
        }
    }
}
