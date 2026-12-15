//! S2_cabacdecbin. Each table row fits in one private frame cell.
//! Dynamic addressing is confined to these 64 rows by both emitters.
use super::*;
use crate::smir::interpret::{
    HEX_AC_NEXT_STATE_LPS_64, HEX_AC_NEXT_STATE_MPS_64, HEX_R_LPS_TABLE_64X4,
};

pub(in crate::smir::lower::cross::hexagon) const CABAC_TABLE: [u64; CABAC_ROWS] = {
    let mut rows = [0; CABAC_ROWS];
    let mut i = 0;
    while i < CABAC_ROWS {
        rows[i] = u32::from_le_bytes(HEX_R_LPS_TABLE_64X4[i]) as u64
            | ((HEX_AC_NEXT_STATE_MPS_64[i] as u64) << 32)
            | ((HEX_AC_NEXT_STATE_LPS_64[i] as u64) << 40);
        i += 1;
    }
    rows
};

const ROW: usize = SCRATCH;
const VAL_MPS: usize = SCRATCH + 1;
const BITPOS: usize = SCRATCH + 2;
const RANGE: usize = SCRATCH + 3;
const OFFSET: usize = SCRATCH + 4;
const LPS: usize = SCRATCH + 5;
const MPS: usize = SCRATCH + 6;
const IS_LPS: usize = SCRATCH + 7;
const RESULT: usize = SCRATCH + 8;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn decbin(&mut self, dst: VReg, pred: VReg, rss: VReg, rtt: VReg) -> Option<()> {
        self.read(A, rtt)?;
        self.constant(Shr, 32);
        self.host.cabac_row();
        self.host.store(ROW, A);
        self.read(A, rtt)?;
        self.extract(40, 1, false)?;
        self.host.store(VAL_MPS, A);
        self.read(A, rtt)?;
        self.constant(And, 31);
        self.host.store(BITPOS, A);

        // Each half wraps independently before the unsigned comparison.
        for (shift, cell) in [(0, RANGE), (32, OFFSET)] {
            self.read(A, rss)?;
            if shift != 0 {
                self.constant(Shr, shift);
            }
            self.host.load(B, BITPOS);
            self.host.binary(Shl, W32);
            self.host.store(cell, A);
        }
        // RANGE[30:29] indexes the four low bytes in the selected row.
        self.host.load(A, RANGE);
        self.constant(Shr, 26);
        self.constant(And, 24);
        self.host.copy(B, A, W64);
        self.host.load(A, ROW);
        self.host.binary(Shr, W64);
        self.constant(And, 0xff);
        self.constant(Shl, 23);
        self.host.store(LPS, A);
        self.host.load(A, RANGE);
        self.constant(And, 0xff80_0000);
        self.host.load(B, LPS);
        self.host.binary(Sub, W32);
        self.host.store(MPS, A);
        self.host.copy(B, A, W64);
        self.host.load(A, OFFSET);
        self.host.compare(Condition::Uge, W32)?;
        self.host.store(IS_LPS, A);
        self.host.copy(C, A, W64);

        // A least-probable symbol consumes the lower MPS subinterval.
        self.host.load(A, OFFSET);
        self.host.load(B, MPS);
        self.host.binary(Sub, W32);
        self.host.load(B, OFFSET);
        self.host.select();
        self.constant(Shl, 32);
        self.host.store(RESULT, A);
        self.host.load(A, LPS);
        self.host.load(B, MPS);
        self.host.select();
        self.host.load(B, RESULT);
        self.host.binary(Or, W64);
        self.host.store(RESULT, A);

        // Row bytes 4 and 5 hold the MPS and LPS successor states.
        self.host.immediate(A, 40);
        self.host.immediate(B, 32);
        self.host.select();
        self.host.copy(B, A, W64);
        self.host.load(A, ROW);
        self.host.binary(Shr, W64);
        self.constant(And, 0xff);
        self.host.load(B, RESULT);
        self.host.binary(Or, W64);
        self.host.store(RESULT, A);

        // Only an LPS at state zero inverts the next MPS bit.
        self.read(A, rtt)?;
        self.extract(32, 6, false)?;
        self.host.immediate(B, 0);
        self.host.compare(Condition::Eq, W32)?;
        self.host.load(B, IS_LPS);
        self.host.binary(And, W32);
        self.host.load(B, VAL_MPS);
        self.host.binary(Xor, W32);
        self.constant(Shl, 8);
        self.host.load(B, RESULT);
        self.host.binary(Or, W64);
        self.write(dst, W64)?;

        // The implicit P0 result is a single decoded bit.
        self.host.load(A, VAL_MPS);
        self.host.load(B, IS_LPS);
        self.host.binary(Xor, W32);
        self.write(pred, W8)
    }
}
