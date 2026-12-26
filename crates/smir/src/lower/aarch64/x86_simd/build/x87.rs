//! x87 control and data instructions.

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{OpKind, SmirOp, X86X87ControlKind, X86X87DataKind, X86X87EnvWidth};
use crate::ir::types::{Address, ArchReg, Condition, OpWidth, SignExtend, VReg, X86Reg};

use super::super::emit::{Failure, Home, ScatterStore};
use super::super::graph::{
    Bit, Bits, Byte, File, Id, Inline, NoInline, Op, X_AND, X_BIC, X_ORR, ZERO_BITS, ZERO_PIECE,
    constant_bits,
};
use super::super::memory::Miss;
use super::super::x87::{X87Insn, has_routine};
use super::Builder;

const CR0_MP_BIT: usize = 1;
const CR0_EM: u64 = 1 << 2;
const CR0_TS_BIT: usize = 3;
const CR0_TS: u64 = 1 << CR0_TS_BIT;
/// Exception flags, stack fault, error summary and busy flag.
const FSW_EXCEPTIONS: u64 = 0x80ff;
const FSW_ES: u64 = 1 << 7;
/// Mask bits of all exceptions.
const FCW_MASKS: u64 = 0x3f;

/// A field of the environment in memory.
struct EnvironmentField {
    /// Offset of the field in the image, in bytes.
    image: usize,
    bits: usize,
    /// Offset and size of the field in the extension state.
    state: i32,
    state_bytes: u8,
}

/// The fields of the protected-mode formats. The selectors of the pointers are
/// not part of the state and read as zero.
fn environment_fields(width: X86X87EnvWidth) -> Vec<EnvironmentField> {
    use X86A64ExtState as Ext;
    let field = |image, bits, state, state_bytes| EnvironmentField {
        image,
        bits,
        state,
        state_bytes,
    };
    match width {
        X86X87EnvWidth::W16 => vec![
            field(0, 16, Ext::FCW_OFFSET, 2),
            field(2, 16, Ext::FSW_OFFSET, 2),
            field(4, 16, Ext::FTW_OFFSET, 2),
            field(6, 16, Ext::FIP_OFFSET, 8),
            field(10, 16, Ext::FDP_OFFSET, 8),
        ],
        X86X87EnvWidth::W32 => vec![
            field(0, 16, Ext::FCW_OFFSET, 2),
            field(4, 16, Ext::FSW_OFFSET, 2),
            field(8, 16, Ext::FTW_OFFSET, 2),
            field(12, 32, Ext::FIP_OFFSET, 8),
            field(18, 11, Ext::FOP_OFFSET, 2),
            field(20, 32, Ext::FDP_OFFSET, 8),
        ],
    }
}

/// Offsets and sizes of the accesses that cover the environment. No access
/// divides a field.
fn environment_accesses(width: X86X87EnvWidth) -> &'static [(usize, u32)] {
    match width {
        X86X87EnvWidth::W16 => &[(0, 8), (8, 4), (12, 2)],
        X86X87EnvWidth::W32 => &[(0, 8), (8, 8), (16, 8), (24, 4)],
    }
}

/// Size of the environment in bytes.
fn environment_length(width: X86X87EnvWidth) -> i64 {
    match width {
        X86X87EnvWidth::W16 => 14,
        X86X87EnvWidth::W32 => 28,
    }
}

/// Number of 16-byte accesses for the 80 bytes of all registers.
const REGISTER_IMAGE_PARTS: usize = 5;

/// Offset of a physical register in the extension state.
fn register_offset(register: usize) -> u16 {
    X86A64ExtState::X87_OFFSET as u16 + 16 * register as u16
}

/// Direction of [`Builder::rotate_x87_registers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotation {
    /// From R0..R7 to ST(0)..ST(7).
    ToLogical,
    /// From ST(0)..ST(7) to R0..R7.
    ToPhysical,
}

impl Builder {
    pub(super) fn x87_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86X87Control { kind, addr } => self.x87_control(*kind, addr.as_ref())?,
            OpKind::X86X87Data {
                kind,
                addr,
                st,
                fop,
            } => {
                if self.p.x87.is_some() || !has_routine(*kind) {
                    return Err(NoInline);
                }
                let operand = match (kind, addr) {
                    (X86X87DataKind::ConditionalMove(condition), _) => {
                        Some(self.is_flag_condition(*condition)?)
                    }
                    (_, Some(address)) => Some(self.address(address)?),
                    (_, None) => None,
                };
                self.p.x87 = Some(X87Insn {
                    kind: *kind,
                    st: *st,
                    fop: *fop,
                    pc: op.guest_pc,
                    operand,
                });
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn x87_control(&mut self, kind: X86X87ControlKind, address: Option<&Address>) -> Inline<()> {
        match kind {
            // MMX instructions. A region has none that CR0.EM or CR0.TS stops.
            X86X87ControlKind::EnterMmx => {
                self.tags = Some(0);
                return self.require_no_pending_exception();
            }
            X86X87ControlKind::EmptyMmx => {
                self.tags = Some(0xffff);
                return self.require_no_pending_exception();
            }
            X86X87ControlKind::Wait => {
                self.require_no_monitored_switch()?;
                return self.require_no_pending_exception();
            }
            _ => self.require_x87_enabled(CR0_EM | CR0_TS)?,
        }
        match kind {
            X86X87ControlKind::Init => self.initialize_x87()?,
            X86X87ControlKind::ClearExceptions => {
                let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
                let kept = constant_bits(!FSW_EXCEPTIONS & 0xffff);
                let status = self.combine(&status, &kept, 16, X_AND)?;
                self.write_x87_field(X86A64ExtState::FSW_OFFSET, 2, &status)?;
            }
            X86X87ControlKind::StoreStatusAx => {
                let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
                let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
                self.write_scalar(rax, &status, OpWidth::W16)?;
            }
            X86X87ControlKind::StoreStatusWord => {
                let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
                self.store_scalar(&status, address.ok_or(NoInline)?, 2)?;
            }
            X86X87ControlKind::StoreControlWord => {
                let control = self.ext_word(X86A64ExtState::FCW_OFFSET, 2);
                self.store_scalar(&control, address.ok_or(NoInline)?, 2)?;
            }
            X86X87ControlKind::LoadControlWord => {
                self.require_no_pending_exception()?;
                let control = self.load_scalar(address.ok_or(NoInline)?, 2)?;
                self.write_x87_field(X86A64ExtState::FCW_OFFSET, 2, &control)?;
                let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
                self.write_x87_status(&status, &control)?;
            }
            X86X87ControlKind::StoreEnvironment(width) => {
                let address = self.address(address.ok_or(NoInline)?)?;
                self.store_environment(address, width)?;
                let control = self.ext_word(X86A64ExtState::FCW_OFFSET, 2);
                let masked = self.combine(&control, &constant_bits(FCW_MASKS), 16, X_ORR)?;
                self.write_x87_field(X86A64ExtState::FCW_OFFSET, 2, &masked)?;
                let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
                self.write_x87_status(&status, &masked)?;
            }
            X86X87ControlKind::LoadEnvironment(width) => {
                self.require_no_pending_exception()?;
                let address = self.address(address.ok_or(NoInline)?)?;
                self.load_environment(address, width)?;
            }
            X86X87ControlKind::SaveState(width) => {
                let address = self.address(address.ok_or(NoInline)?)?;
                self.store_environment(address, width)?;
                let registers = self.add_constant(address, environment_length(width));
                self.store_x87_registers(registers)?;
                self.initialize_x87()?;
            }
            X86X87ControlKind::RestoreState(width) => {
                self.require_no_pending_exception()?;
                let address = self.address(address.ok_or(NoInline)?)?;
                let status = self.load_environment(address, width)?;
                let registers = self.add_constant(address, environment_length(width));
                self.load_x87_registers(registers, &status)?;
            }
            X86X87ControlKind::NoOperation { waits: true } => {
                self.require_no_pending_exception()?;
            }
            X86X87ControlKind::NoOperation { waits: false } => {}
            // The first `match` returned for these.
            X86X87ControlKind::EnterMmx | X86X87ControlKind::EmptyMmx | X86X87ControlKind::Wait => {
                return Err(NoInline);
            }
        }
        Ok(())
    }

    fn initialize_x87(&mut self) -> Inline<()> {
        self.write_x87_field(X86A64ExtState::FCW_OFFSET, 2, &constant_bits(0x037f))?;
        self.write_x87_field(X86A64ExtState::FTW_OFFSET, 2, &constant_bits(0xffff))?;
        for (offset, bytes) in [
            (X86A64ExtState::FSW_OFFSET, 2),
            (X86A64ExtState::FOP_OFFSET, 2),
            (X86A64ExtState::FIP_OFFSET, 8),
            (X86A64ExtState::FDP_OFFSET, 8),
        ] {
            self.write_x87_field(offset, bytes, &ZERO_BITS)?;
        }
        Ok(())
    }

    /// Store ST(0) to ST(7), 10 bytes each and without gaps, in 16-byte parts.
    fn store_x87_registers(&mut self, address: Id) -> Inline<()> {
        let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
        let physical = std::array::from_fn(|register| {
            let op = Op::ExtVector {
                offset: register_offset(register),
                bytes: 16,
            };
            self.graph().add(op, &[], File::V, 16)
        });
        let logical = self.rotate_x87_registers(physical, &status, Rotation::ToLogical)?;
        for part in 0..REGISTER_IMAGE_PARTS {
            let image = std::array::from_fn(|byte| {
                let byte = 16 * part + byte;
                Byte::Of(logical[byte / 10], (byte % 10) as u8)
            });
            let store = ScatterStore {
                address: self.add_constant(address, 16 * part as i64),
                data: self.graph().register(&image)?,
                lane: 0,
                bytes: 16,
                condition: None,
            };
            self.p.scatter.push(store);
        }
        Ok(())
    }

    /// Load ST(0) to ST(7) from the image that [`Self::store_x87_registers`]
    /// writes. `status` is the new status word.
    fn load_x87_registers(&mut self, address: Id, status: &Bits) -> Inline<()> {
        let mut image = [0; REGISTER_IMAGE_PARTS];
        for (part, id) in image.iter_mut().enumerate() {
            let address = self.add_constant(address, 16 * part as i64);
            *id = self.load(address, 16, Miss::Bytes)?[0];
        }
        let mut logical = [0; 8];
        for (register, id) in logical.iter_mut().enumerate() {
            let mut piece = ZERO_PIECE;
            for (byte, from) in piece[..10].iter_mut().zip(10 * register..) {
                *byte = Byte::Of(image[from / 16], (from % 16) as u8);
            }
            *id = self.graph().register(&piece)?;
        }
        let physical = self.rotate_x87_registers(logical, status, Rotation::ToPhysical)?;
        for (register, id) in physical.into_iter().enumerate() {
            let home = Home::ExtVector {
                offset: register_offset(register),
                bytes: 16,
            };
            self.p.outputs.push((home, id));
        }
        Ok(())
    }

    /// Renumber the registers with TOP of `status`. Each bit of TOP moves them
    /// by one, two or four places.
    fn rotate_x87_registers(
        &mut self,
        mut registers: [Id; 8],
        status: &Bits,
        rotation: Rotation,
    ) -> Inline<[Id; 8]> {
        const FSW_TOP: u32 = 11;
        let status = self.graph().scalar(status)?;
        let graph = self.graph();
        for bit in 0..3 {
            let moves = graph.sbfx(status, FSW_TOP + bit, 1);
            let moves = graph.duplicate(8, moves, 0);
            let distance = match rotation {
                Rotation::ToLogical => 1 << bit,
                Rotation::ToPhysical => 8 - (1 << bit),
            };
            registers = std::array::from_fn(|register| {
                let moved = registers[(register + distance) % 8];
                graph.select(moves, moved, registers[register])
            });
        }
        Ok(registers)
    }

    /// Leave the instruction if CR0.MP and CR0.TS are both set, which raises
    /// #NM for `FWAIT`.
    fn require_no_monitored_switch(&mut self) -> Inline<()> {
        let cr0 = self.ext_word(X86A64ExtState::CR0_OFFSET, 8);
        let mut monitors = ZERO_BITS;
        monitors[0] = cr0[CR0_MP_BIT];
        let mut switched = ZERO_BITS;
        switched[0] = cr0[CR0_TS_BIT];
        let raises = self.combine(&monitors, &switched, 1, X_AND)?;
        let raises = self.graph().scalar(&raises)?;
        self.p.guards.push((raises, Failure::Exit));
        Ok(())
    }

    fn require_no_pending_exception(&mut self) -> Inline<()> {
        let status = self.ext_word(X86A64ExtState::FSW_OFFSET, 2);
        let pending = self.combine(&status, &constant_bits(FSW_ES), 16, X_AND)?;
        let pending = self.graph().scalar(&pending)?;
        self.p.guards.push((pending, Failure::Exit));
        Ok(())
    }

    /// Store the environment. The fields between those of
    /// [`environment_fields`] are zero.
    fn store_environment(&mut self, address: Id, width: X86X87EnvWidth) -> Inline<()> {
        let mut image = [ZERO_BITS; 4];
        for field in environment_fields(width) {
            let value = self.ext_word(field.state, field.state_bytes);
            let first = 8 * (field.image % 8);
            image[field.image / 8][first..first + field.bits].copy_from_slice(&value[..field.bits]);
        }
        for &(offset, bytes) in environment_accesses(width) {
            let mut value = ZERO_BITS;
            let first = 8 * (offset % 8);
            value[..64 - first].copy_from_slice(&image[offset / 8][first..]);
            let address = self.add_constant(address, offset as i64);
            self.separate_store(address, &value, bytes)?;
        }
        Ok(())
    }

    /// Load the environment. Returns the new status word.
    fn load_environment(&mut self, address: Id, width: X86X87EnvWidth) -> Inline<Bits> {
        let (mut control, mut status) = (ZERO_BITS, ZERO_BITS);
        for &(offset, bytes) in environment_accesses(width) {
            let address = self.add_constant(address, offset as i64);
            let ids = self.load(address, bytes, Miss::Bytes)?;
            for field in environment_fields(width) {
                if !(offset..offset + bytes as usize).contains(&field.image) {
                    continue;
                }
                let start = (field.image - offset) as u32;
                let count = field.bits.div_ceil(8) as u32;
                let mut value = self.loaded_scalar(&ids, start, count, SignExtend::Zero);
                value[field.bits..].fill(Bit::Const(false));
                if field.state == X86A64ExtState::FSW_OFFSET {
                    status = value;
                    continue;
                }
                if field.state == X86A64ExtState::FCW_OFFSET {
                    control = value;
                }
                self.write_x87_field(field.state, field.state_bytes, &value)?;
            }
        }
        self.write_x87_status(&status, &control)?;
        Ok(status)
    }

    /// Write the status word. ES and B are set if `control` does not mask an
    /// exception flag, as in `X86X87State::update_error_summary`.
    fn write_x87_status(&mut self, status: &Bits, control: &Bits) -> Inline<()> {
        const ES_BIT: usize = 7;
        const BUSY_BIT: usize = 15;

        let flags = self.combine(status, &constant_bits(FCW_MASKS), 16, X_AND)?;
        let mut pending = self.combine(&flags, control, 16, X_BIC)?;
        // Bit 0 of the result is the OR of all six flags.
        for distance in [3, 2, 1] {
            let mut shifted = ZERO_BITS;
            shifted[..16 - distance].copy_from_slice(&pending[distance..16]);
            pending = self.combine(&pending, &shifted, 16, X_ORR)?;
        }
        let mut value = *status;
        value[ES_BIT] = pending[0];
        value[BUSY_BIT] = pending[0];
        self.write_x87_field(X86A64ExtState::FSW_OFFSET, 2, &value)
    }

    fn write_x87_field(&mut self, offset: i32, bytes: u8, value: &Bits) -> Inline<()> {
        let id = self.graph().scalar(value)?;
        let home = Home::ExtWord {
            offset: offset as u16,
            bytes,
        };
        self.p.outputs.push((home, id));
        Ok(())
    }

    /// A register that is not zero if the condition of an `FCMOVcc` holds.
    fn is_flag_condition(&mut self, condition: Condition) -> Inline<Id> {
        let [cf, pf, _, zf, _, _] = self.flag_bits()?;
        let (flags, inverted) = match condition {
            Condition::Ult => ([cf, Bit::Const(false)], false),
            Condition::Uge => ([cf, Bit::Const(false)], true),
            Condition::Eq => ([zf, Bit::Const(false)], false),
            Condition::Ne => ([zf, Bit::Const(false)], true),
            Condition::Ule => ([cf, zf], false),
            Condition::Ugt => ([cf, zf], true),
            Condition::Parity => ([pf, Bit::Const(false)], false),
            Condition::NoParity => ([pf, Bit::Const(false)], true),
            _ => return Err(NoInline),
        };
        let mut value = ZERO_BITS;
        value[..2].copy_from_slice(&flags);
        let id = self.graph().scalar(&value)?;
        if !inverted {
            return Ok(id);
        }
        let mut value = ZERO_BITS;
        value[0] = self.graph().is_zero(id);
        self.graph().scalar(&value)
    }
}
