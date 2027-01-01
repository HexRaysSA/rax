//! One guest instruction that an AArch64 host executes as several A64 ones.

use crate::ir::types::{Address, ArchReg, ArmReg, VReg};

use super::ArmCpuField;

/// Number of general-purpose temporaries of a sequence.
pub const ARM_SEQUENCE_TEMPORARIES: u8 = 3;
/// The temporary that holds the host address of the memory that a sequence with
/// an access uses.
pub const ARM_SEQUENCE_ADDRESS: u8 = 2;
/// The temporary in whose place native code may put the address of the CPU, in a
/// sequence with an access.
pub const ARM_SEQUENCE_CPU: u8 = 1;
/// The temporary that holds the host address of the first allocation tag, in a
/// sequence with an access to tags. Native code does not need the CPU there.
pub const ARM_SEQUENCE_TAGS: u8 = 1;
/// The bits of an instruction where fields for general-purpose temporaries start.
pub(crate) const ARM_SEQUENCE_FIELDS: [u32; 4] = [0, 5, 10, 16];

/// One step of an [`ArmSequence`]. `general` is the number of a general-purpose
/// temporary, `vector` that of a host vector register.
#[derive(Clone, Debug, PartialEq)]
pub enum ArmStep {
    /// The A64 instruction `word`. Every general-purpose register field at a bit
    /// in `general` has the number of a temporary. The sequence declares its
    /// vector registers and whether it writes NZCV.
    Instruction {
        word: u32,
        /// Bits of the word where these fields start: 0, 5, 10 and 16.
        general: u32,
    },
    /// Load all 128 bits of a vector register.
    Constant {
        vector: u8,
        value: u128,
    },
    /// Load a field of the CPU, zero-extended.
    Load {
        general: u8,
        field: ArmCpuField,
    },
    /// Store the low bytes of a temporary to a field of the CPU. In a sequence
    /// with an access, this overwrites the temporary [`ARM_SEQUENCE_CPU`].
    Store {
        general: u8,
        field: ArmCpuField,
    },
    /// Copy a field of 16 bytes to a vector register, or back. Both overwrite
    /// [`ARM_SEQUENCE_CPU`] as [`Self::Store`] does.
    LoadVector {
        vector: u8,
        field: ArmCpuField,
    },
    StoreVector {
        vector: u8,
        field: ArmCpuField,
    },
    /// Copy a guest register or an immediate to a temporary.
    Fetch {
        general: u8,
        register: VReg,
    },
    /// Copy a temporary to a guest register.
    Deliver {
        general: u8,
        register: VReg,
    },
    /// Gather the bits of each doubleword of `source` that `mask` selects at the low end
    /// of `vector`, or, if `deposits`, distribute its low bits to the places that `mask`
    /// selects. The other bits are zero. Only x86-64 hosts have this step, as `PEXT` and
    /// `PDEP`.
    SelectBits {
        vector: u8,
        source: u8,
        mask: u8,
        deposits: bool,
    },
    /// Replace the guest address in the temporary [`ARM_SEQUENCE_ADDRESS`] by the
    /// host address of the element there, see [`ArmElementAccess`].
    Locate,
    /// Let the runtime execute the whole guest instruction instead of the sequence
    /// unless the 64 bits of a temporary are zero. The steps before it only change
    /// temporaries, and FPSR as the instruction does in any case. A sequence with
    /// an `access` has `requires_zero` for this.
    RequireZero {
        general: u8,
    },
}

/// Elements in memory that each have an address of their own.
///
/// If native code cannot reach one of them, the runtime executes the whole guest
/// instruction. A sequence therefore only changes its temporaries before the last
/// [`ArmStep::Locate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmElementAccess {
    /// Size of an element, a power of two up to 8.
    pub bytes: u32,
    pub stores: bool,
}

/// The guest memory that a sequence uses.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmSequenceAccess {
    pub address: Address,
    /// Size of the memory, 1 to 64.
    pub bytes: u32,
    pub stores: bool,
    /// The steps also access the allocation tags of the memory, a byte for each
    /// granule from the host address in [`ARM_SEQUENCE_TAGS`] on. Native code cannot
    /// reach memory without them, and compares none.
    pub tags: bool,
}

/// One guest instruction as a sequence of A64 instructions and of transfers from
/// and to general-purpose temporaries.
///
/// The vector registers of the guest are in the host registers of the same name,
/// and so are NZCV, FPCR and FPSR. The host has no other vector registers. The
/// native code saves the ones in `vector_temporaries`, which the instruction
/// does not name, and restores them after the last step.
///
/// `B`, `CBNZ` of a W register and `TBZ` continue at another step. Their offset
/// counts steps instead of instructions, from the branch itself.
///
/// The host has to implement the instructions, and the CPU with the fields that
/// the sequence uses has to be in `Aarch64GuestRegs::ctx`. The lowerer for
/// x86-64 hosts translates the steps that it knows and rejects the other
/// sequences. The SMIR interpreter does not support the operation.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmSequence {
    /// The guest instruction.
    pub raw: u32,
    /// Runs before native code changes any guest state. If a temporary in
    /// `requires_zero` is not zero then, the runtime executes the whole guest
    /// instruction instead of `steps`. Needs an access, and uses no vector
    /// temporary.
    pub checks: Vec<ArmStep>,
    pub requires_zero: Option<u8>,
    pub steps: Vec<ArmStep>,
    /// The runtime also executes the whole guest instruction if native code
    /// cannot reach this memory.
    pub access: Option<ArmSequenceAccess>,
    /// The memory of all [`ArmStep::Locate`]. There is no `access` then.
    pub elements: Option<ArmElementAccess>,
    /// One bit for each vector register that the steps read.
    pub vector_sources: u32,
    /// One bit for each vector register of the guest that the steps write.
    pub vector_destinations: u32,
    /// One bit for each vector register that the steps use for other values.
    pub vector_temporaries: u32,
    /// Whether the steps write all condition flags. Otherwise they keep them.
    pub writes_flags: bool,
}

fn vectors(mask: u32) -> impl Iterator<Item = VReg> {
    (0..32)
        .filter(move |number| mask >> number & 1 != 0)
        .map(|number| VReg::Arch(ArchReg::Arm(ArmReg::V(number))))
}

fn arm(register: ArmReg) -> VReg {
    VReg::Arch(ArchReg::Arm(register))
}

impl ArmSequence {
    fn all_steps(&self) -> impl Iterator<Item = &ArmStep> {
        self.checks.iter().chain(&self.steps)
    }

    /// Whether the operation has a defined meaning. Whether the instructions
    /// are allocated is left to the creator of the operation.
    pub fn valid(&self) -> bool {
        let accesses_tags = self.access.as_ref().is_some_and(|access| access.tags);
        let first_reserved = match self.access {
            Some(_) if accesses_tags => ARM_SEQUENCE_TAGS,
            Some(_) => ARM_SEQUENCE_ADDRESS,
            None => ARM_SEQUENCE_TEMPORARIES,
        };
        let writable = |general: u8| general < first_reserved;
        let guest_vectors = self.vector_sources | self.vector_destinations;
        let used = guest_vectors | self.vector_temporaries;
        let step_valid = |step: &ArmStep| match *step {
            ArmStep::Instruction { word, general } => {
                let fields = ARM_SEQUENCE_FIELDS;
                general & !fields.iter().fold(0, |all, shift| all | 1 << shift) == 0
                    && fields.into_iter().all(|shift| {
                        general >> shift & 1 == 0
                            || (word >> shift & 31) < u32::from(ARM_SEQUENCE_TEMPORARIES)
                    })
            }
            ArmStep::Constant { vector, .. } => vector < 32 && used >> vector & 1 != 0,
            ArmStep::Load { general, field } => writable(general) && field.valid(),
            ArmStep::Store { general, field } => {
                let is_kept = self.access.is_none() || general != ARM_SEQUENCE_CPU;
                writable(general) && is_kept && field.valid()
            }
            ArmStep::LoadVector { vector, field } | ArmStep::StoreVector { vector, field } => {
                vector < 32 && used >> vector & 1 != 0 && field.holds_vector()
            }
            ArmStep::SelectBits {
                vector,
                source,
                mask,
                ..
            } => [vector, source, mask]
                .into_iter()
                .all(|number| number < 32 && used >> number & 1 != 0),
            ArmStep::Fetch { general, .. } => writable(general),
            ArmStep::Deliver { general, register } => {
                general < ARM_SEQUENCE_TEMPORARIES && !matches!(register, VReg::Imm(_))
            }
            ArmStep::Locate => self.elements.is_some(),
            ArmStep::RequireZero { general } => {
                general < ARM_SEQUENCE_TEMPORARIES && self.access.is_none()
            }
        };
        // The runtime has to find the state before the instruction.
        let last_exit = self.steps.iter().rposition(ArmStep::may_give_up);
        let keeps_state = !self.steps[..last_exit.unwrap_or(0)]
            .iter()
            .any(|step| step.writes_field() || matches!(step, ArmStep::Deliver { .. }));
        let elements_valid = self.elements.is_none_or(|elements| {
            matches!(elements.bytes, 1 | 2 | 4 | 8) && self.access.is_none()
        });
        let checks_change_nothing = self.checks.iter().all(|step| {
            matches!(
                step,
                ArmStep::Instruction { .. } | ArmStep::Load { .. } | ArmStep::Fetch { .. }
            )
        });
        let access_valid = |access: &ArmSequenceAccess| (1..=64).contains(&access.bytes);
        // The register of the first tag cannot also have the address of the CPU.
        self.all_steps().all(step_valid)
            && !(accesses_tags && self.needs_cpu_address())
            && checks_change_nothing
            && keeps_state
            && elements_valid
            && self.requires_zero.is_none_or(writable)
            && (self.access.is_some() || self.requires_zero.is_none())
            && self.access.as_ref().is_none_or(access_valid)
            && guest_vectors & self.vector_temporaries == 0
    }

    /// The guest registers that the steps copy from or to temporaries.
    pub(crate) fn general_registers(&self) -> impl Iterator<Item = VReg> {
        self.all_steps().filter_map(|step| match *step {
            ArmStep::Fetch { register, .. } | ArmStep::Deliver { register, .. } => {
                (!matches!(register, VReg::Imm(_))).then_some(register)
            }
            _ => None,
        })
    }

    /// Registers that the steps may read. All vector destinations count, because
    /// a step can keep a part of them.
    pub(crate) fn sources(&self) -> Vec<VReg> {
        let mut registers: Vec<VReg> = self
            .all_steps()
            .filter_map(|step| match *step {
                ArmStep::Fetch { register, .. } => Some(register),
                _ => None,
            })
            .filter(|register| !matches!(register, VReg::Imm(_)))
            .collect();
        if let Some(access) = &self.access {
            registers.extend(access.address.regs());
        }
        registers.extend(vectors(self.vector_sources | self.vector_destinations));
        registers.extend([arm(ArmReg::Fpcr), arm(ArmReg::Fpsr)]);
        registers
    }

    /// Registers that the steps may write.
    pub(crate) fn destinations(&self) -> Vec<VReg> {
        let delivered = self.steps.iter().filter_map(|step| match *step {
            ArmStep::Deliver { register, .. } => Some(register),
            _ => None,
        });
        delivered
            .chain(vectors(self.vector_destinations))
            .chain([arm(ArmReg::Fpsr)])
            .collect()
    }

    /// Whether the steps load from guest memory, or store to it. Accesses with
    /// acquire or release semantics count as both, which keeps other accesses on
    /// their side.
    pub(crate) fn accesses_memory(&self, stores: bool) -> bool {
        self.stores_to_memory()
            .is_some_and(|own| own == stores || self.is_ordered())
    }

    /// Whether the memory that the steps access is stored to, or `None` if they
    /// access no memory.
    pub(crate) fn stores_to_memory(&self) -> Option<bool> {
        let access = self.access.as_ref().map(|access| access.stores);
        access.or_else(|| self.elements.map(|elements| elements.stores))
    }

    /// Whether a step is `LDAR`, `STLR`, `LDAPR` or `DMB`.
    fn is_ordered(&self) -> bool {
        self.steps.iter().any(|step| match *step {
            ArmStep::Instruction { word, .. } => {
                word & 0x3fbf_fc00 == 0x089f_fc00
                    || word & 0x3fff_fc00 == 0x38bf_c000
                    || word & 0xffff_f0ff == 0xd503_30bf
            }
            _ => false,
        })
    }

    /// Whether the steps change a field of the CPU.
    pub fn writes_fields(&self) -> bool {
        self.steps.iter().any(ArmStep::writes_field)
    }

    /// Whether an AArch64 host needs a register for the address of the CPU.
    pub(crate) fn needs_cpu_address(&self) -> bool {
        self.steps
            .iter()
            .any(|step| step.writes_field() || matches!(step, ArmStep::LoadVector { .. }))
    }
}

impl ArmStep {
    fn writes_field(&self) -> bool {
        matches!(self, Self::Store { .. } | Self::StoreVector { .. })
    }

    /// Whether the runtime may have to execute the guest instruction after this step.
    fn may_give_up(&self) -> bool {
        matches!(self, Self::Locate | Self::RequireZero { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(number: u8) -> VReg {
        arm(ArmReg::X(number))
    }

    fn field() -> ArmCpuField {
        ArmCpuField {
            offset: 12,
            bytes: 4,
        }
    }

    /// `v0 = v1`, with `x3` in V31 and a store of the first temporary.
    fn sequence() -> ArmSequence {
        ArmSequence {
            raw: 0,
            checks: Vec::new(),
            requires_zero: None,
            steps: vec![
                ArmStep::Fetch {
                    general: 1,
                    register: x(3),
                },
                ArmStep::Instruction {
                    word: 0x4e08_0c3f, // dup v31.2d, <1>
                    general: 1 << 5,
                },
                ArmStep::Instruction {
                    word: 0x4ea1_1c20, // mov v0.16b, v1.16b
                    general: 0,
                },
                ArmStep::Store {
                    general: 1,
                    field: field(),
                },
                ArmStep::Deliver {
                    general: 1,
                    register: x(4),
                },
            ],
            access: None,
            elements: None,
            vector_sources: 1 << 1,
            vector_destinations: 1,
            vector_temporaries: 1 << 31,
            writes_flags: false,
        }
    }

    #[test]
    fn operands_are_guest_registers_only() {
        let sequence = sequence();
        assert!(sequence.valid() && sequence.writes_fields());
        let v = |number| arm(ArmReg::V(number));
        let (control, status) = (arm(ArmReg::Fpcr), arm(ArmReg::Fpsr));
        assert_eq!(sequence.sources(), [x(3), v(0), v(1), control, status]);
        assert_eq!(sequence.destinations(), [x(4), v(0), status]);
    }

    #[test]
    fn ordered_steps_keep_other_accesses_on_their_side() {
        const BASE: u32 = (ARM_SEQUENCE_ADDRESS as u32) << 5;
        for (word, stores, ordered) in [
            (0xf940_0000, false, false), // ldr x0, [x0]
            (0xf900_0000, true, false),  // str x0, [x0]
            (0xc8df_fc00, false, true),  // ldar x0, [x0]
            (0x38bf_c000, false, true),  // ldaprb w0, [x0]
            (0x889f_fc00, true, true),   // stlr w0, [x0]
            (0x889f_7c00, true, false),  // stllr w0, [x0]
        ] {
            let mut sequence = sequence();
            assert_eq!(sequence.stores_to_memory(), None);
            sequence.steps = vec![ArmStep::Instruction {
                word: word | BASE,
                general: 1 | 1 << 5,
            }];
            sequence.access = Some(ArmSequenceAccess {
                address: Address::Direct(x(5)),
                bytes: 8,
                stores,
                tags: false,
            });
            assert!(sequence.valid(), "{word:#010x}");
            assert_eq!(sequence.stores_to_memory(), Some(stores), "{word:#010x}");
            assert!(sequence.accesses_memory(stores), "{word:#010x}");
            assert_eq!(sequence.accesses_memory(!stores), ordered, "{word:#010x}");
        }
    }

    #[test]
    fn fields_with_vectors_are_whole_and_aligned() {
        let with_step = |step: ArmStep| {
            let mut sequence = sequence();
            sequence.steps = vec![step];
            (sequence.valid(), sequence.writes_fields())
        };
        for (vector, offset, bytes, valid) in [
            (31, 32, 16, true),
            (0, 32, 16, true),
            (31, 40, 16, false),
            (31, 32, 8, false),
            // No operand of the sequence.
            (2, 32, 16, false),
            (32, 32, 16, false),
        ] {
            let field = ArmCpuField { offset, bytes };
            let context = format!("V{vector}, {field:?}");
            let load = with_step(ArmStep::LoadVector { vector, field });
            assert_eq!(load, (valid, false), "load of {context}");
            let store = with_step(ArmStep::StoreVector { vector, field });
            assert_eq!(store, (valid, true), "store of {context}");
        }
    }

    #[test]
    fn a_field_store_with_an_access_overwrites_a_temporary() {
        for (general, valid) in [(0, true), (ARM_SEQUENCE_CPU, false)] {
            let mut sequence = sequence();
            sequence.steps = vec![ArmStep::Store {
                general,
                field: field(),
            }];
            assert!(sequence.valid() && sequence.needs_cpu_address());
            sequence.access = Some(ArmSequenceAccess {
                address: Address::Direct(x(5)),
                bytes: 16,
                stores: false,
                tags: false,
            });
            assert_eq!(sequence.valid(), valid, "temporary {general}");
        }
    }

    #[test]
    fn an_access_to_tags_takes_a_second_temporary() {
        let with = |step: ArmStep, tags: bool| {
            let mut sequence = sequence();
            sequence.steps = vec![step];
            sequence.access = Some(ArmSequenceAccess {
                address: Address::Direct(x(5)),
                bytes: 16,
                stores: true,
                tags,
            });
            sequence.valid()
        };
        let fetch = |general| ArmStep::Fetch {
            general,
            register: x(3),
        };
        let store_field = ArmStep::Store {
            general: 0,
            field: field(),
        };
        let store_tag = ArmStep::Instruction {
            word: 0x3900_0020, // strb w0, [x1]
            general: 1 | 1 << 5,
        };
        for (step, valid) in [
            (fetch(0), [true, true]),
            (fetch(ARM_SEQUENCE_TAGS), [true, false]),
            (fetch(ARM_SEQUENCE_ADDRESS), [false, false]),
            // This needs the address of the CPU.
            (store_field, [true, false]),
            (store_tag, [true, true]),
        ] {
            let found = [false, true].map(|tags| with(step.clone(), tags));
            assert_eq!(found, valid, "{step:?}");
        }
    }

    #[test]
    fn undefined_sequences_are_invalid() {
        let with = |change: &dyn Fn(&mut ArmSequence)| {
            let mut sequence = sequence();
            change(&mut sequence);
            sequence.valid()
        };
        assert!(with(&|_| {}));
        // A temporary that the guest uses.
        assert!(!with(&|sequence| sequence.vector_temporaries |= 1 << 1));
        // The address is not available without an access, nor can it change.
        let access = |sequence: &mut ArmSequence| {
            sequence.steps.clear();
            sequence.access = Some(ArmSequenceAccess {
                address: Address::Direct(x(5)),
                bytes: 16,
                stores: false,
                tags: false,
            });
        };
        let load = ArmStep::Load {
            general: ARM_SEQUENCE_ADDRESS,
            field: field(),
        };
        assert!(with(&|sequence| sequence.steps.push(load.clone())));
        assert!(!with(&|sequence| {
            access(sequence);
            sequence.steps.push(load.clone());
        }));
        // Only an access has a slow path.
        assert!(!with(&|sequence| sequence.requires_zero = Some(0)));
        assert!(with(&|sequence| {
            access(sequence);
            sequence.requires_zero = Some(0);
        }));
        let require = ArmStep::RequireZero { general: 0 };
        assert!(with(&|sequence| sequence.steps.insert(3, require.clone())));
        assert!(!with(&|sequence| sequence.steps.push(require.clone())));
        assert!(!with(&|sequence| {
            access(sequence);
            sequence.steps.push(require.clone());
        }));
        // Every element has to be found before anything changes.
        let elements = |sequence: &mut ArmSequence, bytes: u32, position: usize| {
            sequence.elements = Some(ArmElementAccess {
                bytes,
                stores: true,
            });
            sequence.steps.insert(position, ArmStep::Locate);
        };
        assert!(with(&|sequence| elements(sequence, 8, 3)));
        assert!(!with(&|sequence| elements(sequence, 8, 4)));
        assert!(!with(&|sequence| elements(sequence, 16, 3)));
        assert!(!with(&|sequence| sequence.steps.insert(0, ArmStep::Locate)));
        assert!(!with(&|sequence| {
            access(sequence);
            elements(sequence, 8, 0);
        }));
        // Checks do not change the CPU.
        assert!(!with(&|sequence| sequence.checks.push(ArmStep::Store {
            general: 0,
            field: field(),
        })));
        // A register field without a temporary.
        assert!(!with(&|sequence| {
            let word = 0x4e08_0c7f; // dup v31.2d, <3>
            let general = 1 << 5;
            let step = ArmStep::Instruction { word, general };
            sequence.steps.push(step);
        }));
    }
}
