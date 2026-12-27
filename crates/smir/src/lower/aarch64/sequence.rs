//! Guest instructions that the host executes as several A64 ones, see
//! [`ArmSequence`], and the vector constants that they load.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};
use crate::hash::FastHashMap;
use crate::ir::ops::{
    ARM_SEQUENCE_ADDRESS, ARM_SEQUENCE_TEMPORARIES, ArmElementAccess, ArmSequence, ArmStep,
};
use crate::ir::types::{Address, OpWidth, VReg};
use crate::lower::LowerError;

use super::fast_tlb::{FastTlbAccess, SlowBranchKind};
use super::linked::Scratches;
use super::{A64_GUEST_CTX_OFFSET, A64_GUEST_V_OFFSET, A64_STATE_REG, Aarch64Lowerer};

/// `LDR (literal)` of a quadword.
const LDR_LITERAL_Q: u32 = 0x9c00_0000;

/// A constant that the instruction at `load` copies to a vector register.
pub(super) struct VectorConstant {
    load: usize,
    vector: u8,
    value: u128,
}

/// The host registers of a sequence.
#[derive(Clone, Copy)]
struct Temporaries {
    registers: [u8; ARM_SEQUENCE_TEMPORARIES as usize],
    /// Receives the address of the CPU before a store to it.
    cpu: Option<u8>,
    /// For the lookup of an element.
    lookup: Option<[u8; 2]>,
    stack_bytes: u32,
}

impl Temporaries {
    /// `word` with host registers in the fields at the bits in `general`.
    fn renamed(&self, word: u32, general: u32) -> u32 {
        [0, 5, 16]
            .into_iter()
            .filter(|shift| general >> shift & 1 != 0)
            .fold(word, |word, shift| {
                let number = (word >> shift & 31) as usize;
                word & !(31 << shift) | u32::from(self.registers[number]) << shift
            })
    }
}

/// The bits of a branch between steps that have its offset, and the number of
/// steps from the branch to its target.
fn step_branch(word: u32) -> Option<(u32, usize)> {
    let mask: u32 = match word >> 24 {
        0x14..=0x17 => 0x03ff_ffff, // b
        0x35 => 0x7_ffff << 5,      // cbnz of a W register
        0x36 => 0x3fff << 5,        // tbz
        _ => return None,
    };
    let distance = (word & mask) >> mask.trailing_zeros();
    Some((mask, distance as usize))
}

impl Aarch64Lowerer {
    pub(super) fn lower_sequence(
        &mut self,
        guest_pc: u64,
        sequence: &ArmSequence,
    ) -> Result<(), LowerError> {
        let operands: Vec<VReg> = sequence.general_registers().collect();
        if let Some(elements) = sequence.elements {
            return self.lower_element_sequence(guest_pc, sequence, elements, &operands);
        }
        let Some(access) = &sequence.access else {
            let avoid = self.physical_registers(operands.iter().copied());
            let count = usize::from(ARM_SEQUENCE_TEMPORARIES);
            let stores = usize::from(sequence.writes_fields());
            let scratches = self.take_scratches(&avoid, count + stores, true)?;
            let temporaries = Temporaries {
                registers: [0, 1, 2].map(|index| scratches.registers[index]),
                cpu: scratches.registers.get(count).copied(),
                lookup: None,
                stack_bytes: scratches.stack_bytes(),
            };
            self.emit_sequence_steps(sequence, temporaries)?;
            self.release_scratches(&scratches);
            return Ok(());
        };

        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 sequence with access {access:x?}"),
            });
        }
        let interpreted = self.interpreted_access(guest_pc, access.bytes, access.stores, false);
        if !self.wide_fast_tlb_supported(&access.address) {
            return self.emit_access_callout(interpreted, &access.address);
        }
        let table_offset = if access.stores {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        } else {
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        };
        let mut probe = self.emit_fast_tlb_probe_in(
            table_offset,
            &access.address,
            &operands,
            access.bytes,
            false,
        )?;
        const { assert!(ARM_SEQUENCE_ADDRESS == 2) };
        let [first, second] = probe.free();
        let temporaries = Temporaries {
            registers: [first, second, probe.host_addr()],
            cpu: None,
            lookup: None,
            stack_bytes: probe.stack_bytes(),
        };
        for step in &sequence.checks {
            self.emit_sequence_step(step, temporaries)?;
        }
        if let Some(general) = sequence.requires_zero {
            let register = temporaries.registers[usize::from(general)];
            let site = self.code.position();
            self.emit(0xb500_0000 | u32::from(register)); // cbnz register, <interpret>
            probe
                .branch_sites
                .push((site, SlowBranchKind::Cbnz(register)));
        }
        self.emit_sequence_steps(sequence, temporaries)?;
        self.finish_fast_tlb_access(
            guest_pc,
            &access.address,
            probe,
            FastTlbAccess::Host(interpreted),
        );
        Ok(())
    }

    /// Lower a sequence whose elements each have their own address. After a
    /// failed lookup, the runtime executes the instruction from the start.
    fn lower_element_sequence(
        &mut self,
        guest_pc: u64,
        sequence: &ArmSequence,
        elements: ArmElementAccess,
        operands: &[VReg],
    ) -> Result<(), LowerError> {
        const ZERO: u8 = 31;
        let nowhere = Address::Absolute(0);
        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 sequence with elements {elements:x?}"),
            });
        }
        if !self.wide_fast_tlb_supported(&nowhere) {
            return self.emit_instruction_helper(guest_pc, sequence.raw, None);
        }
        let avoid = self.physical_registers(operands.iter().copied());
        let scratches = self.take_scratches(&avoid, 5, true)?;
        let [first, second, address, page, entry] =
            [0, 1, 2, 3, 4].map(|index| scratches.registers[index]);
        const { assert!(ARM_SEQUENCE_ADDRESS == 2) };
        let temporaries = Temporaries {
            registers: [first, second, address],
            cpu: None,
            lookup: Some([page, entry]),
            stack_bytes: scratches.stack_bytes(),
        };
        let misses = self.emit_sequence_steps(sequence, temporaries)?;

        // A failed lookup leaves the values of the guest in the slots.
        let done = self.code.position();
        self.emit(0x1400_0000); // b <done>
        for (site, kind) in misses {
            let (register, nonzero) = match kind {
                SlowBranchKind::Cbz(register) => (register, false),
                SlowBranchKind::Cbnz(register) => (register, true),
            };
            self.patch_compare_branch_to_current(site, register, nonzero)?;
        }
        self.emit_vector_slots(sequence.vector_temporaries, true);
        let interpret = (self.code.position(), SlowBranchKind::Cbz(ZERO));
        self.emit(0xb400_0000 | u32::from(ZERO)); // cbz xzr, <interpret>
        self.patch_branch_to_current(done)?;

        let access = FastTlbAccess::Instruction {
            raw: sequence.raw,
            target: None,
        };
        self.finish_inline_access(guest_pc, &nowhere, vec![interpret], scratches, access);
        Ok(())
    }

    /// Emit the steps with the temporaries that they need. Returns the branches
    /// that failed lookups take, while the vector temporaries are in use.
    fn emit_sequence_steps(
        &mut self,
        sequence: &ArmSequence,
        temporaries: Temporaries,
    ) -> Result<Vec<(usize, SlowBranchKind)>, LowerError> {
        // While native code runs, the slots of the vector registers are unused.
        self.emit_vector_slots(sequence.vector_temporaries, false);
        let mut misses = Vec::new();
        let mut starts = Vec::with_capacity(sequence.steps.len() + 1);
        for step in &sequence.steps {
            starts.push(self.code.position());
            if let (ArmStep::Locate, Some(elements)) = (step, sequence.elements) {
                self.emit_element_lookup(elements, temporaries, &mut misses)?;
            } else {
                self.emit_sequence_step(step, temporaries)?;
            }
        }
        starts.push(self.code.position());
        self.patch_step_branches(sequence, temporaries, &starts)?;
        self.emit_vector_slots(sequence.vector_temporaries, true);
        Ok(misses)
    }

    /// Let the branches between steps, which start at `starts`, reach their
    /// targets.
    fn patch_step_branches(
        &mut self,
        sequence: &ArmSequence,
        temporaries: Temporaries,
        starts: &[usize],
    ) -> Result<(), LowerError> {
        for (index, step) in sequence.steps.iter().enumerate() {
            let ArmStep::Instruction { word, general } = *step else {
                continue;
            };
            let Some((mask, distance)) = step_branch(word) else {
                continue;
            };
            let target = starts.get(index + distance);
            let target = *target.ok_or_else(|| LowerError::UnsupportedOp {
                op: format!("AArch64 branch {word:#010x} out of a sequence"),
            })?;
            let offset = Self::branch_scaled_imm(starts[index], target, mask.count_ones())?;
            let renamed = temporaries.renamed(word, general) & !mask;
            let word = renamed | offset << mask.trailing_zeros();
            self.code.patch_u32(starts[index], word);
        }
        Ok(())
    }

    /// Replace the guest address of an element by its host address.
    fn emit_element_lookup(
        &mut self,
        elements: ArmElementAccess,
        temporaries: Temporaries,
        misses: &mut Vec<(usize, SlowBranchKind)>,
    ) -> Result<(), LowerError> {
        let address = temporaries.registers[usize::from(ARM_SEQUENCE_ADDRESS)];
        let Some([page, entry]) = temporaries.lookup else {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 element without registers for its lookup".into(),
            });
        };
        let table_offset = if elements.stores {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        } else {
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        };
        let table = self.emit_slot_value(table_offset as u32, entry);
        if self.linked.is_none() {
            misses.push((self.code.position(), SlowBranchKind::Cbz(table)));
            self.emit(0xb400_0000 | u32::from(table)); // cbz table, <miss>
        }
        // The number of the page selects the entry, with the tag and the distance
        // to the host address.
        let last_bit = 12 + A64_FAST_TLB_BITS - 1;
        self.emit_bitfield(page, address, 0b10, 12, last_bit, OpWidth::W64)?;
        self.emit_addsub_shifted(entry, table, page, false, false, 0, 4, OpWidth::W64)?;
        let (tag, distance) = (page, entry);
        const LDP: u32 = 0xa940_0000;
        self.emit(LDP | u32::from(distance) << 10 | u32::from(entry) << 5 | u32::from(tag));
        self.emit_addsub_reg(entry, address, distance, false, false, OpWidth::W64)?;

        // The tag is the page of the last byte, or the runtime makes the access.
        if elements.bytes > 1 {
            let last = i64::from(elements.bytes - 1);
            self.emit_addsub_imm(address, address, last, false, false, OpWidth::W64)?;
        }
        self.emit_logic_imm_mask(address, address, 0b00, !0xfff, OpWidth::W64)?;
        self.emit_logic_reg_n(tag, tag, address, 0b10, false, OpWidth::W64)?; // eor
        misses.push((self.code.position(), SlowBranchKind::Cbnz(tag)));
        self.emit(0xb500_0000 | u32::from(tag)); // cbnz tag, <miss>
        self.emit_mov_reg(address, entry, OpWidth::W64)
    }

    /// Load or store the vector registers in `mask` in their slots of the state.
    fn emit_vector_slots(&mut self, mask: u32, load: bool) {
        const LDR: u32 = 0x3dc0_0000;
        const STR: u32 = 0x3d80_0000;
        for number in (0..32).filter(|number| mask >> number & 1 != 0) {
            let slot = (A64_GUEST_V_OFFSET + number * 16) / 16;
            let opcode = if load { LDR } else { STR };
            self.emit(opcode | slot << 10 | u32::from(A64_STATE_REG) << 5 | number);
        }
    }

    fn emit_sequence_step(
        &mut self,
        step: &ArmStep,
        temporaries: Temporaries,
    ) -> Result<(), LowerError> {
        let Temporaries {
            registers,
            cpu,
            stack_bytes,
            ..
        } = temporaries;
        let host = |general: u8| registers[usize::from(general)];
        match *step {
            ArmStep::Instruction { word, general } => {
                self.emit(temporaries.renamed(word, general));
                Ok(())
            }
            ArmStep::Locate => Err(LowerError::UnsupportedOp {
                op: "AArch64 element without an access".into(),
            }),
            ArmStep::Constant { vector, value } => {
                self.emit_vector_constant(vector, value);
                Ok(())
            }
            ArmStep::Load { general, field } => {
                let register = host(general);
                self.emit_ldst_unsigned(register, A64_STATE_REG, 3, 0b01, A64_GUEST_CTX_OFFSET / 8);
                self.emit_cpu_field_access(register, register, field, true)
            }
            ArmStep::Store { general, field } => {
                let cpu = cpu.ok_or_else(|| LowerError::UnsupportedOp {
                    op: "AArch64 sequence that accesses memory and the CPU".into(),
                })?;
                self.emit_ldst_unsigned(cpu, A64_STATE_REG, 3, 0b01, A64_GUEST_CTX_OFFSET / 8);
                self.emit_cpu_field_access(host(general), cpu, field, false)
            }
            ArmStep::Fetch { general, register } => {
                self.emit_fetch_stored(host(general), register, stack_bytes)
            }
            ArmStep::Deliver { general, register } => {
                self.emit_deliver_loaded(host(general), register, stack_bytes)
            }
        }
    }

    /// Load a constant that [`Self::emit_vector_constants`] emits.
    fn emit_vector_constant(&mut self, vector: u8, value: u128) {
        self.vector_constants.push(VectorConstant {
            load: self.code.position(),
            vector,
            value,
        });
        self.emit(LDR_LITERAL_Q);
    }

    /// Emit the constants that the function loads, each of them once.
    pub(super) fn emit_vector_constants(&mut self) -> Result<(), LowerError> {
        const NOP: u32 = 0xd503_201f;
        let loads = std::mem::take(&mut self.vector_constants);
        if loads.is_empty() {
            return Ok(());
        }
        while self.code.position() % 16 != 0 {
            self.emit(NOP);
        }
        let mut positions = FastHashMap::default();
        for constant in loads {
            let position = *positions.entry(constant.value).or_insert_with(|| {
                let position = self.code.position();
                for shift in [0, 32, 64, 96] {
                    self.emit((constant.value >> shift) as u32);
                }
                position
            });
            let imm19 = Self::branch_scaled_imm(constant.load, position, 19)?;
            let word = LDR_LITERAL_Q | imm19 << 5 | u32::from(constant.vector);
            self.code.patch_u32(constant.load, word);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::{ArmCpuField, ArmRuntimeOp, OpKind, SmirOp};
    use crate::ir::types::{ArchReg, ArmReg, BlockId, FunctionId, OpId};
    use crate::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::lower::SmirLowerer;

    fn words(sequences: Vec<ArmSequence>) -> Vec<u32> {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.ops = sequences
            .into_iter()
            .map(|sequence| {
                let kind = OpKind::ArmRuntime(ArmRuntimeOp::Sequence(Box::new(sequence)));
                SmirOp::new(OpId(0), 0x1000, kind)
            })
            .collect();
        block.terminator = Terminator::Return { values: Vec::new() };
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        function.add_block(block);
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&function).unwrap();
        let code = lowerer.finalize().unwrap();
        code.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    fn sequence(steps: Vec<ArmStep>) -> ArmSequence {
        ArmSequence {
            raw: 0,
            checks: Vec::new(),
            requires_zero: None,
            steps,
            access: None,
            elements: None,
            vector_sources: 1 << 1,
            vector_destinations: 1,
            vector_temporaries: 1 << 31,
            writes_flags: false,
        }
    }

    #[test]
    fn constants_follow_the_code_once() {
        let value = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
        let constant = ArmStep::Constant { vector: 31, value };
        let add = ArmStep::Instruction {
            word: 0x4ebf_8420, // add v0.4s, v1.4s, v31.4s
            general: 0,
        };
        let steps = vec![constant, add];
        let code = words(vec![sequence(steps.clone()), sequence(steps)]);
        let constants: Vec<usize> = (0..code.len())
            .filter(|&index| code[index] == 0x0302_0100)
            .collect();
        assert_eq!(constants.len(), 1, "{code:08x?}");
        let position = constants[0];
        assert_eq!(position % 4, 0);
        let expected = [0x0302_0100, 0x0706_0504, 0x0b0a_0908, 0x0f0e_0d0c];
        assert_eq!(code[position..], expected);
        let loads: Vec<usize> = (0..position)
            .filter(|&index| code[index] >> 24 == 0x9c)
            .collect();
        assert_eq!(loads.len(), 2);
        for load in loads {
            let distance = (position - load) as u32;
            assert_eq!(code[load], 0x9c00_0000 | distance << 5 | 31);
            assert_eq!(code[load - 1] & 0xffc0_03ff, 0x3d80_039f); // str q31, [x28, #]
            assert_eq!(code[load + 1], 0x4ebf_8420);
            assert_eq!(code[load + 2] & 0xffc0_03ff, 0x3dc0_039f); // ldr q31, [x28, #]
        }
    }

    #[test]
    fn general_fields_name_scratch_registers() {
        let x0 = VReg::Arch(ArchReg::Arm(ArmReg::X(0)));
        let field = ArmCpuField {
            offset: 8,
            bytes: 4,
        };
        let code = words(vec![sequence(vec![
            ArmStep::Fetch {
                general: 1,
                register: x0,
            },
            ArmStep::Load { general: 0, field },
            ArmStep::Instruction {
                word: 0x8a01_0002, // and <2>, <0>, <1>
                general: 1 | 1 << 5 | 1 << 16,
            },
            ArmStep::Store { general: 2, field },
            ArmStep::Deliver {
                general: 2,
                register: x0,
            },
        ])]);
        let and = code
            .iter()
            .position(|word| word & 0xffe0_fc00 == 0x8a00_0000)
            .unwrap_or_else(|| panic!("{code:08x?}"));
        let word = code[and];
        let (result, first, second) = (word & 31, word >> 5 & 31, word >> 16 & 31);
        assert!(![result, first, second].contains(&0), "x0 is the operand");
        // mov second, x0; ldr first, [x28, #]; ldr first, [first, #8]
        assert_eq!(code[and - 3], 0xaa00_03e0 | second);
        assert_eq!(code[and - 2] & 0xffc0_03ff, 0xf940_0380 | first);
        assert_eq!(code[and - 1], 0xb940_0800 | first << 5 | first);
        // ldr cpu, [x28, #]; str result, [cpu, #8]; mov x0, result
        let cpu = code[and + 1] & 31;
        assert!(![result, first, second].contains(&cpu));
        assert_eq!(code[and + 2], 0xb900_0800 | cpu << 5 | result);
        assert_eq!(code[and + 3], 0xaa00_03e0 | result << 16);
    }
}
