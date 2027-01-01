//! Legacy SSE instructions as the steps of a longer sequence.

/// An instruction with a `ModRM` byte.
///
/// The fields are those of a VEX prefix: the maps 1, 2 and 3 stand for `0F`, `0F 38`
/// and `0F 3A`, and the prefixes 1, 2 and 3 for `66`, `F3` and `F2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub map: u8,
    pub prefix: u8,
    pub opcode: u8,
    /// `REX.W` or `VEX.W`.
    pub wide: bool,
}

pub const fn insn(map: u8, prefix: u8, opcode: u8) -> Insn {
    Insn {
        map,
        prefix,
        opcode,
        wide: false,
    }
}

pub(super) const MOVUPS: Insn = insn(1, 0, 0x10);
pub(super) const MOVUPS_STORE: Insn = insn(1, 0, 0x11);
pub(super) const MOVAPS: Insn = insn(1, 0, 0x28);
pub(super) const PAND: Insn = insn(1, 1, 0xDB);
/// `!first & second`
pub(super) const PANDN: Insn = insn(1, 1, 0xDF);
pub(super) const POR: Insn = insn(1, 1, 0xEB);
pub(super) const PXOR: Insn = insn(1, 1, 0xEF);
pub(super) const PCMPEQD: Insn = insn(1, 1, 0x76);
pub(super) const PCMPGTD: Insn = insn(1, 1, 0x66);
pub(super) const PSHUFD: Insn = insn(1, 1, 0x70);
pub(super) const MOVD_LOAD: Insn = insn(1, 1, 0x6E);
pub(super) const MOVD_STORE: Insn = insn(1, 1, 0x7E);
pub(super) const LDMXCSR_STMXCSR: Insn = insn(1, 0, 0xAE);
/// `ModRM.reg` of the two instructions with the opcode of [`LDMXCSR_STMXCSR`].
pub(super) const LOAD: u8 = 2;
pub(super) const STORE: u8 = 3;

/// Shifts by an immediate. `ModRM.reg` selects the direction.
pub(super) const SHIFT_DWORDS: Insn = insn(1, 1, 0x72);
pub(super) const SHIFT_QWORDS: Insn = insn(1, 1, 0x73);
pub(super) const RIGHT: u8 = 2;
pub(super) const RIGHT_ARITHMETIC: u8 = 4;
pub(super) const LEFT: u8 = 6;
/// Shift of the complete register by bytes, with the opcode of [`SHIFT_QWORDS`].
pub(super) const RIGHT_BYTES: u8 = 3;

/// Source of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// A vector register, or a general one where the instruction takes one.
    Register(u8),
    Constant([u8; 16]),
    /// Position in the slots of the sequence. Each has 16 bytes.
    Slot(i32),
}

pub(super) const ZERO: Value = Value::Constant([0; 16]);

/// The slot with this number.
pub(super) const fn slot(index: i32) -> Value {
    Value::Slot(16 * index)
}

/// Same 32-bit value in every element.
pub(super) fn dwords(value: u32) -> Value {
    qwords(u64::from(value) << 32 | u64::from(value))
}

/// Same 64-bit value in every element.
pub(super) fn qwords(value: u64) -> Value {
    Value::Constant((u128::from(value) << 64 | u128::from(value)).to_le_bytes())
}

/// Constant from the value of every byte.
pub(super) fn bytes(value: impl Fn(usize) -> u8) -> Value {
    Value::Constant(std::array::from_fn(value))
}

/// Emits the steps of a sequence.
pub trait Steps {
    /// A legacy instruction. A value in memory can have any address.
    fn step(&mut self, insn: Insn, register: u8, source: Value, immediate: Option<u8>);

    /// Copy 16 bytes to a vector register.
    fn get(&mut self, register: u8, source: Value);

    /// Copy a vector register to the slot with this number.
    fn put(&mut self, index: i32, register: u8);

    /// A legacy instruction with two registers.
    fn registers(&mut self, insn: Insn, register: u8, source: u8) {
        self.step(insn, register, Value::Register(source), None);
    }

    /// Shift the elements of a register by an immediate.
    fn shift(&mut self, insn: Insn, direction: u8, register: u8, distance: u8) {
        self.step(insn, direction, Value::Register(register), Some(distance));
    }
}
