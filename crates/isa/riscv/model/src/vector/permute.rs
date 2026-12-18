//! RVV register permutation operations with whole-group snapshot semantics.

use super::{Insn, Trap, VLENB, VectorUnit};

impl VectorUnit<'_> {
    pub(super) fn exec_whole_register_move(&mut self, insn: &Insn, vm: bool) -> Result<(), Trap> {
        let nreg = match insn.rs1 {
            0 => 1u8,
            1 => 2,
            3 => 4,
            7 => 8,
            _ => return Err(Trap::illegal(insn.raw)),
        };
        if !vm || insn.rd % nreg != 0 || insn.rs2 % nreg != 0 {
            return Err(Trap::illegal(insn.raw));
        }

        let total_bytes = usize::from(nreg) * VLENB as usize;
        let sew_bytes = self.sew_bytes();
        let effective_length = total_bytes / sew_bytes;
        let first_byte = (self.vstart as usize).min(effective_length) * sew_bytes;

        // Source and destination groups may overlap because they have the same
        // EEW. Snapshot the complete source group so the result is independent
        // of copy direction, then preserve every prestart element.
        let mut source = [0u8; 8 * VLENB as usize];
        for (offset, byte) in source[..total_bytes].iter_mut().enumerate() {
            *byte = self.velem(insn.rs2, offset, 1) as u8;
        }
        for (offset, byte) in source[first_byte..total_bytes].iter().enumerate() {
            self.set_velem(insn.rd, first_byte + offset, 1, u64::from(*byte));
        }
        Ok(())
    }
}
