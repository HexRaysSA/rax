//! Streaming mode and the tiles of ZA.
//!
//! PSTATE.SM, PSTATE.ZA and the rows of ZA are fields of the CPU, and so are the
//! predicate registers, which a change of PSTATE.SM clears. `MRS` of SVCR loads
//! its field.
//! [`rax_a64_instruction_helper`](super::helper::rax_a64_instruction_helper)
//! executes the other instructions with the registers of the region. The CPU
//! neither decodes them nor receives the registers.

use core::mem::offset_of;

use super::*;
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::fp_access::is_streaming_instruction;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::ir::ops::{ArmCpuField, ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{ArchReg, ArmReg, VReg};

/// `MRS X0, SVCR`.
const READ_CONTROL: u32 = 0xd53b_4240;

/// Whether the helper executes `word` without the CPU if the tiles that it uses
/// are accessible.
pub(super) fn is_streaming_function(word: u32) -> bool {
    is_streaming_instruction(word) && word & !31 != READ_CONTROL
}

/// The operation of `word` if it reads SVCR, for a CPU with SME.
pub(super) fn control_read(word: u32) -> Option<OpKind> {
    if word & !31 != READ_CONTROL {
        return None;
    }
    if word & 31 == 31 {
        return Some(OpKind::Nop);
    }
    Some(OpKind::ArmRuntime(ArmRuntimeOp::Load {
        dst: VReg::Arch(ArchReg::Arm(ArmReg::X((word & 31) as u8))),
        field: ArmCpuField {
            offset: offset_of!(AArch64Cpu, svcr) as u32,
            bytes: 1,
        },
    }))
}

impl AArch64Cpu {
    /// Execute `word` in the registers of a region if it changes the mode or
    /// uses ZA. Returns `false` if the CPU has to execute it.
    ///
    /// The region has checked on entry that SME is accessible, and it only has
    /// these instructions for a CPU with SME.
    pub(super) fn execute_streaming_function(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
    ) -> bool {
        if !is_streaming_function(word) {
            return false;
        }
        // A region without floating point leaves the registers in the CPU.
        let with_fp = self.jit.native_fp;
        if word >> 24 == 0xd5 {
            let value = registers.x.get((word & 31) as usize);
            if self.write_streaming_control(word, value.copied().unwrap_or(0)) {
                if with_fp {
                    registers.v.fill(0);
                    registers.fpsr = u64::from(self.fpsr);
                } else {
                    self.v.fill(0);
                }
            }
        } else {
            let [left, right] = [5, 16].map(|field| {
                let number = (word >> field & 31) as usize;
                if with_fp {
                    let [low, high] = [2 * number, 2 * number + 1].map(|half| registers.v[half]);
                    u128::from(low) | u128::from(high) << 64
                } else {
                    self.v[number]
                }
            });
            if !self.use_tiles(word, left, right) {
                return false;
            }
        }
        self.jit_count(|stats| stats.count_helped(word));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_read_of_the_control_register_is_inline() {
        for word in [
            0xd503_477f, // smstart
            0xd503_427f, // smstop sm
            0xd51b_4243, // msr svcr, x3
            0xc008_00ff, // zero {za}
            0xa082_2820, // smopa za0.s, p2/m, p1/m, z1.b, z2.b
            0xa1a2_2833, // umops za3.s, p2/m, p1/m, z1.b, z2.b
        ] {
            assert!(is_streaming_function(word), "{word:#010x}");
            assert!(control_read(word).is_none(), "{word:#010x}");
        }
        assert!(!is_streaming_function(0xd53b_4243)); // mrs x3, svcr
        assert!(control_read(0xd53b_4243).is_some());
        assert!(control_read(0xd53b_4200).is_none()); // mrs x0, nzcv
        assert!(!is_streaming_function(0xd503_417f)); // smstop without a target
    }
}
