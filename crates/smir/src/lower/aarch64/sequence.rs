//! Guest instructions that the host executes as several A64 ones, see
//! [`ArmSequence`], and the vector constants that they load.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::FastHashMap;
use crate::ir::ops::{ARM_SEQUENCE_ADDRESS, ARM_SEQUENCE_TEMPORARIES, ArmSequence, ArmStep};
use crate::ir::types::VReg;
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
    stack_bytes: u32,
}

impl Aarch64Lowerer {
    pub(super) fn lower_sequence(
        &mut self,
        guest_pc: u64,
        sequence: &ArmSequence,
    ) -> Result<(), LowerError> {
        let operands: Vec<VReg> = sequence.general_registers().collect();
        let Some(access) = &sequence.access else {
            let avoid = self.physical_registers(operands.iter().copied());
            let count = usize::from(ARM_SEQUENCE_TEMPORARIES);
            let stores = usize::from(sequence.writes_fields());
            let scratches = self.take_scratches(&avoid, count + stores, true)?;
            let temporaries = Temporaries {
                registers: [0, 1, 2].map(|index| scratches.registers[index]),
                cpu: scratches.registers.get(count).copied(),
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

    fn emit_sequence_steps(
        &mut self,
        sequence: &ArmSequence,
        temporaries: Temporaries,
    ) -> Result<(), LowerError> {
        // While native code runs, the slots of the vector registers are unused.
        self.emit_vector_slots(sequence.vector_temporaries, false);
        for step in &sequence.steps {
            self.emit_sequence_step(step, temporaries)?;
        }
        self.emit_vector_slots(sequence.vector_temporaries, true);
        Ok(())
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
        } = temporaries;
        let host = |general: u8| registers[usize::from(general)];
        match *step {
            ArmStep::Instruction { word, general } => {
                let renamed = [0, 5, 16]
                    .into_iter()
                    .filter(|shift| general >> shift & 1 != 0)
                    .fold(word, |word, shift| {
                        let register = u32::from(host((word >> shift & 31) as u8));
                        word & !(31 << shift) | register << shift
                    });
                self.emit(renamed);
                Ok(())
            }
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
