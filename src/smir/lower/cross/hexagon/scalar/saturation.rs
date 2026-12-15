//! Hexagon V69 pp. 612–613 and 620. Compute the selected result first,
//! then apply saturation once to avoid status from the unused direction.
use super::*;

const SOURCE: usize = SCRATCH;
const COUNT: usize = SCRATCH + 1;
const FORWARD: usize = SCRATCH + 2;
const REVERSE: usize = SCRATCH + 3;

impl<H: Host> Compiler<'_, H> {
    /// Replace A by the bound if the specified comparison succeeds.
    /// Keep a copy of the input in the given scratch cell.
    fn bound(&mut self, cond: Condition, limit: u64, input: usize) -> Option<()> {
        self.host.store(input, A);
        self.host.immediate(B, limit);
        self.host.compare(cond, W64)?;
        self.host.copy(C, A, W64);
        self.host.immediate(A, limit);
        self.host.load(B, input);
        self.host.select();
        Some(())
    }

    /// The caller has sign-extended the source to 64 bits. Both signed
    /// and unsigned destination clamps compare this source as signed.
    pub(super) fn clamp(&mut self, bits: u8, signed: bool, set_ovf: bool) -> Option<()> {
        if !matches!(bits, 8 | 16 | 32) {
            return None;
        }
        let (lo, hi) = if signed {
            let sign = 1i64 << (bits - 1);
            (-sign, sign - 1)
        } else {
            (0, (1i64 << bits) - 1)
        };
        self.bound(Condition::Slt, lo as u64, SOURCE)?;
        self.bound(Condition::Sgt, hi as u64, COUNT)?;
        if set_ovf {
            self.host.copy(C, A, W64);
            self.host.load(B, SOURCE);
            self.host.compare(Condition::Ne, W64)?;
            self.host.load(B, OVERFLOW);
            self.host.binary(Or, W64);
            self.host.store(OVERFLOW, A);
            self.host.copy(A, C, W64);
        }
        Some(())
    }

    /// A holds the raw count. Both hosts mask variable 64-bit shifts to
    /// six bits. For a negative seven-bit count, !count & 63 is the
    /// magnitude minus one. The final one-bit shift handles -64 without
    /// an unwanted wrap to a zero shift.
    fn shift_arm(&mut self, op: Binary, reverse: bool, saturating: bool) -> Option<()> {
        if reverse {
            self.constant(Xor, u64::MAX);
        }
        if saturating && matches!(op, Shl) {
            // At 32 or more, every nonzero i32 overflows while zero stays
            // zero. Capping the magnitude at 32 keeps even i32::MIN << 32
            // representable as i64 and preserves the original sign.
            self.constant(And, 63);
            self.bound(Condition::Ugt, 32 - u64::from(reverse), REVERSE)?;
        }
        self.host.copy(B, A, W64);
        self.host.load(A, SOURCE);
        self.host.binary(op, W64);
        if reverse {
            self.constant(op, 1);
        }
        Some(())
    }

    pub(super) fn bidirectional(
        &mut self,
        src: &SrcOperand,
        amount: &SrcOperand,
        kind: u8,
        width: OpWidth,
        saturating: bool,
    ) -> Option<()> {
        if !matches!(width, W32 | W64) || kind > 3 {
            return None;
        }
        let arithmetic = kind < 2;
        let right = if arithmetic { Sar } else { Shr };
        let (forward, reverse) = if kind & 1 == 0 {
            (Shl, right)
        } else {
            (right, Shl)
        };
        self.operand(A, src)?;
        if width == W32 {
            self.extract(0, 32, arithmetic)?;
        }
        self.host.store(SOURCE, A);
        self.operand(A, amount)?;
        self.host.store(COUNT, A);
        self.shift_arm(forward, false, saturating)?;
        self.host.store(FORWARD, A);
        self.host.load(A, COUNT);
        self.shift_arm(reverse, true, saturating)?;
        self.host.store(REVERSE, A);
        self.host.load(A, COUNT);
        self.constant(And, 0x40);
        self.host.copy(C, A, W64);
        self.host.load(A, REVERSE);
        self.host.load(B, FORWARD);
        self.host.select();
        Some(())
    }
}
