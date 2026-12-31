//! A64 instructions that native code completes with the CPU that entered it.

use crate::ir::types::{ArchReg, ArmReg, VReg};

use super::ArmSequence;

/// A field of the CPU that `Aarch64GuestRegs::ctx` points to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmCpuField {
    /// Offset from the start of the CPU, a multiple of `bytes`.
    pub offset: u32,
    /// Size of the field: 1, 4 or 8, or 16 for a vector register.
    pub bytes: u8,
}

impl ArmCpuField {
    pub(super) fn valid(self) -> bool {
        matches!(self.bytes, 1 | 4 | 8) && self.offset % u32::from(self.bytes) == 0
    }

    pub(super) fn holds_vector(self) -> bool {
        self.bytes == 16 && self.offset % 16 == 0
    }
}

/// An instruction, or a part of one, that needs the CPU behind the registers.
///
/// Whoever creates the operation has to run the code with that CPU in
/// `Aarch64GuestRegs::ctx`. The SMIR interpreter does not support it.
#[derive(Clone, Debug, PartialEq)]
pub enum ArmRuntimeOp {
    /// `Aarch64GuestRegs::instruction_helper_fn` executes the guest instruction
    /// `raw`. Native code continues after it, or leaves with the state that the
    /// callback stored.
    Execute {
        raw: u32,
        /// Receives the address that a branch continues at.
        target: Option<VReg>,
    },
    /// Load a field, zero-extended to 64 bits.
    Load { dst: VReg, field: ArmCpuField },
    /// Store the low bytes of a register or an immediate to a field.
    Store { src: VReg, field: ArmCpuField },
    /// An AArch64 host executes these instructions instead. The lowerer for x86-64
    /// hosts translates each of them.
    Sequence(Box<ArmSequence>),
    /// Copy the `A64LevelTables` at `offset` in the CPU to the register file, and
    /// set the event register if `sets_event`.
    ///
    /// No access of guest memory and no `Execute` may follow in the region, which may
    /// have copies of the former tables in host registers.
    SelectLevel { offset: u32, sets_event: bool },
    /// Copy the word at `offset` in the CPU to `Aarch64GuestRegs::jump_table_ptr`.
    /// The branch that ends the region then looks for its target there.
    SelectRegions { offset: u32 },
}

/// Registers that an instruction uses.
#[derive(Default)]
struct Effects {
    sources: Vec<VReg>,
    destinations: Vec<VReg>,
    reads_flags: bool,
    writes_flags: bool,
    memory: bool,
}

impl Effects {
    fn read(mut self, registers: impl IntoIterator<Item = VReg>) -> Self {
        self.sources.extend(registers);
        self
    }

    /// Registers that the instruction may write. They count as sources too,
    /// because it can keep a part of them, or not write them at all.
    fn update(mut self, registers: impl IntoIterator<Item = VReg>) -> Self {
        for register in registers {
            self.sources.push(register);
            self.destinations.push(register);
        }
        self
    }

    fn flags(mut self) -> Self {
        self.reads_flags = true;
        self.writes_flags = true;
        self
    }

    fn memory(mut self) -> Self {
        self.memory = true;
        self
    }
}

const SP: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Sp));

/// The general-purpose register `number`, or nothing for `XZR`.
fn x(number: u32) -> Option<VReg> {
    let number = number & 31;
    (number != 31).then_some(VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))))
}

/// The general-purpose register `number`, where 31 is SP.
fn x_or_sp(number: u32) -> VReg {
    x(number).unwrap_or(SP)
}

fn v(number: u32) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V((number & 31) as u8)))
}

fn every_general() -> impl Iterator<Item = VReg> {
    (0..31).filter_map(x).chain([SP])
}

fn every_vector() -> impl Iterator<Item = VReg> {
    (0..32).map(v)
}

/// Whether `raw` is `SVC`, `HVC`, `SMC`, `BRK`, `ERET`, `ERETAA` or `ERETAB`.
fn changes_level(raw: u32) -> bool {
    matches!(
        raw & 0xffe0_001f,
        0xd400_0001 | 0xd400_0002 | 0xd400_0003 | 0xd420_0000
    ) || matches!(raw, 0xd69f_03e0 | 0xd69f_0bff | 0xd69f_0fff)
}

/// What the instruction `raw` may read and write, or `None` if it is in no class
/// that the operation represents.
fn effects(raw: u32) -> Option<Effects> {
    let matches = |mask: u32, value: u32| raw & mask == value;
    let (rd, rn, rm) = (raw & 31, raw >> 5 & 31, raw >> 16 & 31);
    let effects = Effects::default();
    Some(match raw >> 25 & 15 {
        // SVE. Accesses have bits [31:29] from 0b100.
        0b0010 => {
            let effects = effects
                .update(every_general())
                .update(every_vector())
                .flags();
            if raw >> 31 != 0 {
                effects.memory()
            } else {
                effects
            }
        }
        // Scalar floating point and Advanced SIMD.
        0b0111 | 0b1111 => effects
            .read(every_vector())
            .read(x(rn))
            .update([v(rd)])
            .update(x(rd))
            .flags(),
        // Loads and stores. The fields name single registers and pairs.
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            let numbers = [rd, rd + 1, raw >> 10 & 31, rm, rm + 1];
            let effects = effects
                .update(numbers.into_iter().filter_map(x))
                .update([x_or_sp(rn)])
                .flags()
                .memory();
            if raw >> 26 & 1 != 0 {
                effects.update(every_vector())
            } else {
                effects
            }
        }
        0b1000 | 0b1001 => {
            // ADDG and SUBG. Other values of bits [15:14] are UNDEFINED.
            if !matches(0xbfc0_c000, 0x9180_0000) {
                return None;
            }
            effects.read([x_or_sp(rn)]).update([x_or_sp(rd)])
        }
        0b0101 | 0b1101 => {
            let one_source = matches(0xffff_0000, 0xdac1_0000) && raw >> 10 & 63 <= 17;
            // SUBP, IRG, GMI and PACGA.
            let two_sources = matches(0xffe0_fc00, 0x9ac0_0000)
                || matches(0xffe0_f800, 0x9ac0_1000)
                || matches(0xffe0_fc00, 0x9ac0_3000);
            let subtract_with_flags = matches(0xffe0_fc00, 0xbac0_0000);
            if one_source {
                effects.read([x_or_sp(rn)]).update(x(rd))
            } else if two_sources {
                effects
                    .read([x_or_sp(rn), x_or_sp(rm)])
                    .update([x_or_sp(rd)])
            } else if subtract_with_flags {
                effects
                    .read([x_or_sp(rn), x_or_sp(rm)])
                    .update(x(rd))
                    .flags()
            } else {
                return None;
            }
        }
        0b1010 | 0b1011 => {
            if matches(0xfe9f_f800, 0xd61f_0800) {
                // Authenticated branches, calls and returns.
                let effects = effects.read(x(rn)).read([x_or_sp(rd), SP]);
                if raw >> 21 & 3 == 1 {
                    effects.update(x(30))
                } else {
                    effects
                }
            } else if changes_level(raw) {
                // An exception saves the flags and a return restores them. Both can
                // select another SP. ELR, SPSR and ESR are fields of the CPU.
                effects.update([SP]).flags()
            } else if matches(0xffff_f01f, 0xd503_201f) {
                // Hints. Those with fixed operands authenticate or sign.
                match raw >> 5 & 0x7f {
                    7 | 24..=31 => effects.read([SP]).update(x(30)),
                    8 | 10 | 12 | 14 => effects.read(x(16)).update(x(17)),
                    _ => effects,
                }
            } else if matches(0xffc0_0000, 0xd500_0000) {
                // System registers, PSTATE fields, barriers and maintenance.
                // SPSel selects another SP.
                let effects = effects.update(x(rd)).update([SP]);
                let effects = if matches(0xffff_ff80, 0xd53b_2400) {
                    // RNDR and RNDRRS.
                    effects.flags()
                } else if matches(0xffff_f8ff, 0xd503_407f) || matches(0xffff_ffe0, 0xd51b_4240) {
                    // SMSTART, SMSTOP and MSR SVCR. A change of PSTATE.SM clears
                    // the vector registers.
                    effects.update(every_vector())
                } else {
                    effects
                };
                if matches(0xffd8_0000, 0xd508_0000) {
                    effects.memory()
                } else {
                    effects
                }
            } else {
                return None;
            }
        }
        // ZERO of ZA tiles, and the sums of 8-bit outer products in a tile. ZA is a
        // part of the CPU.
        _ if matches(0xffff_ff00, 0xc008_0000) => effects,
        _ if matches(0xfec0_000c, 0xa080_0000) => effects.read([v(rn), v(rm)]),
        _ => return None,
    })
}

impl ArmRuntimeOp {
    /// Whether the operation has a defined meaning. Whether the instruction is
    /// allocated is left to the callback that executes it.
    pub fn valid(&self) -> bool {
        match *self {
            Self::Execute { raw, target } => {
                effects(raw).is_some() && target.is_none_or(|target| target.is_virtual())
            }
            Self::Load { field, .. } | Self::Store { field, .. } => field.valid(),
            Self::Sequence(ref sequence) => sequence.valid(),
            Self::SelectLevel { offset, .. } | Self::SelectRegions { offset } => offset % 8 == 0,
        }
    }

    pub(crate) fn sources(&self) -> Vec<VReg> {
        match *self {
            Self::Execute { raw, .. } => {
                effects(raw).map_or_else(Vec::new, |effects| effects.sources)
            }
            Self::Load { .. } | Self::SelectLevel { .. } | Self::SelectRegions { .. } => Vec::new(),
            Self::Store { src, .. } => vec![src],
            Self::Sequence(ref sequence) => sequence.sources(),
        }
    }

    pub(crate) fn destinations(&self) -> Vec<VReg> {
        match *self {
            Self::Execute { raw, target } => {
                let mut registers =
                    effects(raw).map_or_else(Vec::new, |effects| effects.destinations);
                registers.extend(target);
                registers
            }
            Self::Load { dst, .. } => vec![dst],
            Self::Store { .. } | Self::SelectLevel { .. } | Self::SelectRegions { .. } => {
                Vec::new()
            }
            Self::Sequence(ref sequence) => sequence.destinations(),
        }
    }

    /// Whether the operation may read NZCV. The flags that an instruction may
    /// write count too, because it can leave them alone.
    pub(crate) fn uses_flags(&self) -> bool {
        match *self {
            Self::Execute { raw, .. } => {
                effects(raw).is_some_and(|effects| effects.reads_flags || effects.writes_flags)
            }
            Self::Load { .. }
            | Self::Store { .. }
            | Self::SelectLevel { .. }
            | Self::SelectRegions { .. } => false,
            Self::Sequence(ref sequence) => sequence.writes_flags,
        }
    }

    pub(crate) fn reads_memory(&self) -> bool {
        self.accesses_memory(false)
    }

    pub(crate) fn writes_memory(&self) -> bool {
        self.accesses_memory(true)
    }

    /// An interpreted instruction with an access can be a load or a store.
    fn accesses_memory(&self, stores: bool) -> bool {
        match *self {
            Self::Execute { raw, .. } => effects(raw).is_some_and(|effects| effects.memory),
            Self::Load { .. }
            | Self::Store { .. }
            | Self::SelectLevel { .. }
            | Self::SelectRegions { .. } => false,
            Self::Sequence(ref sequence) => sequence.accesses_memory(stores),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn execute(raw: u32) -> ArmRuntimeOp {
        ArmRuntimeOp::Execute { raw, target: None }
    }

    #[test]
    fn destinations_are_the_registers_that_an_instruction_may_write() {
        let x = |number: u8| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
        let v = |number: u8| VReg::Arch(ArchReg::Arm(ArmReg::V(number)));
        for (raw, name, destinations) in [
            (0xd503_233f_u32, "paciasp", vec![x(30)]),
            (0xd503_211f, "pacia1716", vec![x(17)]),
            (0xd503_20ff, "xpaclri", vec![x(30)]),
            (0xd503_209f, "sev", vec![]),
            (0xdac1_0020, "pacia x0, x1", vec![x(0)]),
            (0x9ac3_3041, "pacga x1, x2, x3", vec![x(1)]),
            (0x9adf_13ff, "irg sp, sp", vec![SP]),
            (0x9181_0c20, "addg x0, x1, #16, #3", vec![x(0)]),
            (0xbac3_0041, "subps x1, x2, x3", vec![x(1)]),
            (0xd61f_081f, "braaz x0", vec![]),
            (0xd63f_0c3f, "blrabz x1", vec![x(30)]),
            (0xd65f_0bff, "retaa", vec![]),
            (
                0xce63_c041,
                "sm3partw1 v1.4s, v2.4s, v3.4s",
                vec![v(1), x(1)],
            ),
            (0xd538_4100, "mrs x0, sp_el0", vec![x(0), SP]),
            (0xd500_41bf, "msr spsel, #1", vec![SP]),
            (0xd400_0001, "svc #0", vec![SP]),
            (0xd41f_ffe2, "hvc #0xffff", vec![SP]),
            (0xd400_0003, "smc #0", vec![SP]),
            (0xd420_0000, "brk #0", vec![SP]),
            (0xd69f_03e0, "eret", vec![SP]),
            (0xd69f_0bff, "eretaa", vec![SP]),
            (0xd69f_0fff, "eretab", vec![SP]),
        ] {
            assert_eq!(execute(raw).destinations(), destinations, "{name}");
        }
        for (raw, name) in [
            (0xd503_477f_u32, "smstart"),
            (0xd503_437f, "smstart sm"),
            (0xd503_427f, "smstop sm"),
            (0xd51b_4242, "msr svcr, x2"),
        ] {
            let destinations = execute(raw).destinations();
            assert!((0..32).all(|n| destinations.contains(&v(n))), "{name}");
        }
        for (raw, name, sources) in [
            (0xc008_00ff_u32, "zero {za}", vec![]),
            (
                0xa082_2420,
                "smopa za0.s, p1/m, p1/m, z1.b, z2.b",
                vec![v(1), v(2)],
            ),
        ] {
            assert_eq!(execute(raw).destinations(), [], "{name}");
            assert_eq!(execute(raw).sources(), sources, "{name}");
        }
        let sve = execute(0x0420_0000).destinations(); // add z0.b, z0.b, z0.b
        assert_eq!(sve.len(), 31 + 1 + 32);
        let ldtr = execute(0xf840_0861).destinations(); // ldtr x1, [x3]
        assert!(ldtr.contains(&x(1)) && !ldtr.contains(&v(1)));
    }

    #[test]
    fn a_possible_destination_is_a_source() {
        for raw in [0xd503_233f, 0x0420_0000, 0xf840_0861, 0xd538_4100] {
            let sources = execute(raw).sources();
            for register in execute(raw).destinations() {
                assert!(sources.contains(&register), "{raw:#010x} {register:?}");
            }
        }
    }

    #[test]
    fn only_accesses_and_maintenance_use_memory() {
        for (raw, memory) in [
            (0xa400_4000, true),  // ld1b {z0.b}, p0/z, [x0, x0]
            (0x0420_0000, false), // add z0.b, z0.b, z0.b
            (0xf840_0861, true),  // ldtr x1, [x3]
            (0xd50b_7420, true),  // dc zva, x0
            (0xd538_4100, false), // mrs x0, sp_el0
            (0xd503_233f, false), // paciasp
        ] {
            assert_eq!(execute(raw).reads_memory(), memory, "{raw:#010x}");
            assert_eq!(execute(raw).writes_memory(), memory, "{raw:#010x}");
        }
    }

    #[test]
    fn other_instructions_are_not_represented() {
        for raw in [
            0x9100_0400, // add x0, x0, #1
            0x8b01_0000, // add x0, x0, x1
            0xd61f_0000, // br x0
            0x1400_0001, // b
            0xd440_0000, // hlt #0
            0xd4a0_0001, // dcps1 #0
            0xd6bf_03e0, // drps
            0x0000_0000, // udf #0
        ] {
            assert!(!execute(raw).valid(), "{raw:#010x}");
        }
        let field = |offset, bytes| ArmRuntimeOp::Load {
            dst: VReg::virt(0),
            field: ArmCpuField { offset, bytes },
        };
        assert!(field(16, 8).valid() && field(12, 4).valid() && field(3, 1).valid());
        assert!(!field(12, 8).valid() && !field(6, 4).valid() && !field(16, 2).valid());
        let select = |offset| ArmRuntimeOp::SelectLevel {
            offset,
            sets_event: false,
        };
        assert!(select(16).valid() && !select(12).valid());
        let select = |offset| ArmRuntimeOp::SelectRegions { offset };
        assert!(select(16).valid() && !select(12).valid());
    }
}
