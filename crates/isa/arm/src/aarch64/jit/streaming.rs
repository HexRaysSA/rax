//! Streaming mode and the tiles of ZA.
//!
//! PSTATE.SM, PSTATE.ZA and the rows of ZA are fields of the CPU, and so are the
//! predicate registers, which a change of PSTATE.SM clears. [Host code](streaming_code)
//! loads and stores them. Only a write of a register to SVCR that changes a mode calls
//! [`rax_a64_instruction_helper`](super::helper::rax_a64_instruction_helper), which
//! executes it with the registers of the region. The CPU neither decodes the
//! instruction nor receives the registers.
//!
//! PSTATE.SM decides which vector instructions are illegal and which control
//! permits the others. So a region is for one mode, and its [`JitModeTag`] contains
//! it. An illegal instruction ends the region, and the CPU takes the exception. An
//! instruction that [can change the mode](changes_streaming_mode) ends it too, but
//! native code continues in the region behind it, like after a branch. The runtime
//! keeps [the tables of both modes](AArch64Cpu::jit_provide_mode_links) for that.

use core::mem::offset_of;

use super::link::{LINKED_LEVELS, linked_level};
use super::sve_vectors::{Cleared, cleared_registers, tile_operation};
use super::system::{NATIVE_FPSR, aarch32_flags_field, byte_field, load, logic, store};
use super::*;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::FPCR_NEP;
use crate::aarch64::execute::sme::STREAMING_CHANGE_FPSR;
use rax_model_arm::common::fp_access::is_streaming_instruction;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmCpuField, ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{ArchReg, ArmReg, OpWidth, SrcOperand, VReg};

/// `MRS X0, SVCR`.
const READ_CONTROL: u32 = 0xd53b_4240;
/// `MSR SVCR, X0`.
const WRITE_CONTROL: u32 = 0xd51b_4240;

/// PSTATE.SM and PSTATE.ZA in SVCR.
const STREAMING: i64 = 1 << 0;
const TILES: i64 = 1 << 1;

/// Whether the helper executes `word` without the CPU if the tiles that it uses
/// are accessible.
pub(super) fn is_streaming_function(word: u32) -> bool {
    is_streaming_instruction(word) && word & !31 != READ_CONTROL
}

/// The values that `SMSTART`, `SMSTOP`, or `MSR SVCR` with the zero register gives to
/// PSTATE.SM and PSTATE.ZA. `None` stands for one that it keeps.
fn new_modes(word: u32) -> Option<[Option<bool>; 2]> {
    /// Bits of `SMSTART` and `SMSTOP`.
    const STARTS: u32 = 1 << 8;
    const SELECTS_STREAMING: u32 = 1 << 9;
    const SELECTS_TILES: u32 = 1 << 10;

    if word == WRITE_CONTROL | 31 {
        return Some([Some(false); 2]);
    }
    let starts_or_stops = is_streaming_function(word) && word >> 16 == 0xd503;
    starts_or_stops.then(|| {
        [SELECTS_STREAMING, SELECTS_TILES]
            .map(|selected| (word & selected != 0).then_some(word & STARTS != 0))
    })
}

/// Whether `word` can change PSTATE.SM, which is `streaming` before it.
pub(super) fn changes_streaming_mode(word: u32, streaming: bool) -> bool {
    match new_modes(word) {
        Some([new, _]) => new.is_some_and(|new| new != streaming),
        None => word & !31 == WRITE_CONTROL,
    }
}

/// Whether `word` is an outer product, which is illegal outside of streaming mode.
fn is_outer_product(word: u32) -> bool {
    is_streaming_function(word) && word >> 24 & 0xfe == 0xa0
}

/// Native code for an instruction of SME.
pub(super) struct StreamingCode {
    /// Computes a register that is not 0 if `operations` do not apply.
    pub(super) guard: Option<(Vec<OpKind>, VReg)>,
    /// Whether the helper then executes the instruction. Otherwise it faults.
    pub(super) has_function: bool,
    pub(super) operations: Vec<OpKind>,
}

/// Host code for the instruction `word` of SME on `cpu`, which has SME, or `None` if
/// the helper has to execute it. `temporary` names a new virtual register.
pub(super) fn streaming_code(
    cpu: &AArch64Cpu,
    word: u32,
    mut temporary: impl FnMut() -> VReg,
) -> Option<StreamingCode> {
    let plain = |operations| StreamingCode {
        guard: None,
        has_function: false,
        operations,
    };
    if let Some(kind) = control_read(word) {
        return Some(plain(vec![kind]));
    }
    let control = temporary();
    if let Some(modes) = new_modes(word) {
        return Some(plain(mode_change(cpu, word, modes, control)?));
    }
    if word & !31 == WRITE_CONTROL {
        // The usual write restores the value that the register already has.
        let source = VReg::Arch(ArchReg::Arm(ArmReg::X((word & 31) as u8)));
        let difference = vec![
            load(control, byte_field!(svcr)),
            logic!(Xor, control, control, SrcOperand::Reg(source)),
            logic!(And, control, control, SrcOperand::Imm(STREAMING | TILES)),
        ];
        return Some(StreamingCode {
            guard: Some((difference, control)),
            has_function: true,
            operations: vec![OpKind::Nop],
        });
    }
    if is_outer_product(word) && !cpu.is_streaming() {
        return None;
    }
    let has_no_tiles = vec![
        load(control, byte_field!(svcr)),
        logic!(And, control, control, SrcOperand::Imm(TILES)),
        logic!(Xor, control, control, SrcOperand::Imm(TILES)),
    ];
    Some(StreamingCode {
        guard: Some((has_no_tiles, control)),
        has_function: false,
        operations: vec![tile_operation(word)?],
    })
}

/// The operation of `word` if it reads SVCR, for a CPU with SME.
fn control_read(word: u32) -> Option<OpKind> {
    if word & !31 != READ_CONTROL {
        return None;
    }
    if word & 31 == 31 {
        return Some(OpKind::Nop);
    }
    let register = VReg::Arch(ArchReg::Arm(ArmReg::X((word & 31) as u8)));
    Some(load(register, byte_field!(svcr)))
}

/// Set PSTATE.SM and PSTATE.ZA to `modes` for the instruction `word`, with the effects
/// of [`AArch64Cpu::write_streaming_control`]. Uses the register `control`.
fn mode_change(
    cpu: &AArch64Cpu,
    word: u32,
    [streaming, tiles]: [Option<bool>; 2],
    control: VReg,
) -> Option<Vec<OpKind>> {
    let was_streaming = cpu.is_streaming();
    let is_streaming = streaming.unwrap_or(was_streaming);
    let changes = is_streaming != was_streaming;
    if changes && cpu.fpcr & FPCR_NEP != 0 {
        // Native code computes with NEP in one of the modes only.
        return None;
    }
    let bit = if is_streaming { STREAMING } else { 0 };

    let mut operations = Vec::new();
    // The rows are zero while PSTATE.ZA is 0, so only its end has to clear them.
    let cleared = Cleared {
        vectors: changes,
        tiles: tiles == Some(false),
    };
    if cleared.vectors || cleared.tiles {
        operations.push(cleared_registers(word, cleared, STREAMING_CHANGE_FPSR)?);
    }
    if changes {
        operations.extend(predicate_fields().map(|field| store(VReg::Imm(0), field)));
        if NATIVE_FPSR != u32::MAX {
            let flags = i64::from(STREAMING_CHANGE_FPSR >> 24);
            operations.push(store(VReg::Imm(flags), aarch32_flags_field()));
        }
    }
    if let Some(tiles) = tiles {
        let value = if tiles { bit | TILES } else { bit };
        operations.push(store(VReg::Imm(value), byte_field!(svcr)));
    } else if changes {
        operations.extend([
            load(control, byte_field!(svcr)),
            logic!(And, control, control, SrcOperand::Imm(TILES)),
            logic!(Or, control, control, SrcOperand::Imm(bit)),
            store(control, byte_field!(svcr)),
        ]);
    }
    if changes {
        let tables = offset_of!(AArch64Cpu, jit.mode_links);
        let level = linked_level(cpu.current_el, cpu.sp_sel);
        let index = LINKED_LEVELS * usize::from(is_streaming) + level;
        operations.push(OpKind::ArmRuntime(ArmRuntimeOp::SelectRegions {
            offset: (tables + 8 * index) as u32,
        }));
    }
    if operations.is_empty() {
        operations.push(OpKind::Nop);
    }
    Some(operations)
}

/// The predicate registers and FFR, in as few fields as their alignment permits.
fn predicate_fields() -> impl Iterator<Item = ArmCpuField> {
    const FIRST: u32 = offset_of!(AArch64Cpu, sve_p) as u32;
    const BYTES: u32 = 64;
    const STEP: u32 = if FIRST % 8 == 0 { 8 } else { 4 };

    let first_fault = ArmCpuField {
        offset: offset_of!(AArch64Cpu, sve_ffr) as u32,
        bytes: 4,
    };
    let predicates = (0..BYTES / STEP).map(|index| ArmCpuField {
        offset: FIRST + STEP * index,
        bytes: STEP as u8,
    });
    predicates.chain([first_fault])
}

impl AArch64Cpu {
    /// Provide the regions that native code continues in after a change of PSTATE.SM
    /// at the current exception level. The PC selects the half of the address space.
    /// Without `links`, native code leaves there instead.
    ///
    /// Returns `Aarch64GuestRegs::jump_table_ptr` outside of streaming mode and in it.
    /// They are the same for a CPU without SME.
    pub(super) fn jit_provide_mode_links(&mut self, links: bool) -> [u64; 2] {
        let (el, control) = (self.current_el, self.svcr);
        let (with_fp, bounds) = (self.jit.native_fp, self.pc_bounds);
        let mut address = |cpu: &mut Self| {
            let mode = cpu.jit_mode_tag();
            if links {
                cpu.jit.links.address(el, with_fp, mode, bounds)
            } else {
                cpu.jit.links.no_links()
            }
        };
        if !self.config.features.contains(ArmFeatures::SME) {
            return [address(self); 2];
        }
        let level = linked_level(el, self.sp_sel);
        let addresses = [0, 1].map(|streaming| {
            self.svcr = control & !1 | streaming;
            address(self)
        });
        self.svcr = control;
        for (links, address) in self.jit.mode_links.iter_mut().zip(addresses) {
            links[level] = address;
        }
        addresses
    }

    /// Execute `word` at `pc` in the registers of a region if it changes the mode or
    /// uses ZA. Returns `false` if the CPU has to execute it.
    ///
    /// The region has checked on entry that SME is accessible, and it only has
    /// these instructions for a CPU with SME.
    pub(super) fn execute_streaming_function(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
        pc: u64,
    ) -> bool {
        if !is_streaming_function(word) {
            return false;
        }
        // A region without floating point leaves the registers in the CPU.
        let with_fp = self.jit.native_fp;
        if word >> 24 == 0xd5 {
            // The region continues here if it ends with the instruction.
            registers.pc = pc.wrapping_add(4);
            let value = registers.x.get((word & 31) as usize);
            let fpcr = self.guest_fpcr(registers.fpcr);
            if self.write_streaming_control(word, value.copied().unwrap_or(0)) {
                if with_fp {
                    registers.v.fill(0);
                    registers.fpsr = u64::from(self.fpsr);
                    // Only one of the modes hides NEP.
                    self.fpcr = fpcr;
                    registers.fpcr = self.native_fpcr();
                } else {
                    self.v.fill(0);
                }
                let links = &self.jit.mode_links[usize::from(self.svcr & 1)];
                registers.jump_table_ptr = links[linked_level(self.current_el, self.sp_sel)];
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
            if self.use_tiles(word, left, right).is_err() {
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
    fn only_the_read_of_the_control_register_is_no_function() {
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
            assert_eq!(is_outer_product(word), word >> 28 == 0xa, "{word:#010x}");
        }
        assert!(!is_streaming_function(0xd53b_4243)); // mrs x3, svcr
        assert!(control_read(0xd53b_4243).is_some());
        assert!(control_read(0xd53b_4200).is_none()); // mrs x0, nzcv
        assert!(!is_streaming_function(0xd503_417f)); // smstop without a target
    }

    #[test]
    fn a_change_of_the_mode_depends_on_the_current_one() {
        // Whether the instruction can change the mode outside of streaming mode and
        // in it.
        for (word, changes) in [
            (0xd503_477f, [true, false]),  // smstart
            (0xd503_437f, [true, false]),  // smstart sm
            (0xd503_457f, [false, false]), // smstart za
            (0xd503_467f, [false, true]),  // smstop
            (0xd503_427f, [false, true]),  // smstop sm
            (0xd503_447f, [false, false]), // smstop za
            (0xd51b_4243, [true, true]),   // msr svcr, x3
            (0xd51b_425f, [false, true]),  // msr svcr, xzr
            (0xd53b_4243, [false, false]), // mrs x3, svcr
            (0xc008_00ff, [false, false]), // zero {za}
            (0xd503_417f, [false, false]), // smstop without a target
            (0xd51b_4200, [false, false]), // msr nzcv, x0
            (0x5e00_4300, [false, false]), // sha256h q0, q24, v0.4s
        ] {
            for (streaming, changes) in [false, true].into_iter().zip(changes) {
                assert_eq!(
                    changes_streaming_mode(word, streaming),
                    changes,
                    "{word:#010x}, streaming: {streaming}"
                );
            }
        }
    }

    #[test]
    fn a_change_of_the_mode_clears_every_predicate() {
        let first = offset_of!(AArch64Cpu, sve_p) as u32;
        let first_fault = offset_of!(AArch64Cpu, sve_ffr) as u32;
        let mut bytes: Vec<u32> = predicate_fields()
            .inspect(|&field| {
                let src = VReg::Imm(0);
                assert!(ArmRuntimeOp::Store { src, field }.valid(), "{field:?}");
            })
            .flat_map(|field| (0..u32::from(field.bytes)).map(move |byte| field.offset + byte))
            .collect();
        bytes.sort_unstable();
        let mut expected: Vec<u32> = (first..first + 64)
            .chain(first_fault..first_fault + 4)
            .collect();
        expected.sort_unstable();
        assert_eq!(bytes, expected);
    }
}
