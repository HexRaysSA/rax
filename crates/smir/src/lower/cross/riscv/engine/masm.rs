//! Host instructions the RISC-V region compiler is written against.
//!
//! Every method emits a complete operation on host registers. An
//! implementation may use its private scratch registers and must leave every
//! other register that is not named as a destination unchanged. Unless a method
//! says otherwise it may change the host condition flags.

use crate::lower::LowerError;

/// Distance of the stores that touch the pages of a large region frame. It is
/// the smallest page size of the supported hosts.
pub(in crate::lower::cross::riscv) const STACK_PROBE_BYTES: u32 = 4096;

/// Host general-purpose register number.
pub(in crate::lower::cross::riscv) type Gpr = u8;
/// Host SIMD register number.
pub(in crate::lower::cross::riscv) type Simd = u8;

/// Position in the generated code that branches can refer to before it is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::lower::cross::riscv) struct Label(pub usize);

/// Integer comparison result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Cc {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

impl Cc {
    pub fn negate(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Ult => Self::Uge,
            Self::Ule => Self::Ugt,
            Self::Ugt => Self::Ule,
            Self::Uge => Self::Ult,
            Self::Slt => Self::Sge,
            Self::Sle => Self::Sgt,
            Self::Sgt => Self::Sle,
            Self::Sge => Self::Slt,
        }
    }
}

/// Results of a division that are used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum DivResults {
    Quotient,
    Remainder,
    Both,
}

/// Two-operand integer operation. The `*Not` forms complement the second
/// operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Alu {
    Add,
    Sub,
    And,
    Or,
    Xor,
    AndNot,
    OrNot,
    XorNot,
}

/// Shift or rotate by an amount taken modulo the operand width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Shift {
    Shl,
    Shr,
    Sar,
    Ror,
}

/// One-operand integer operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Unary {
    /// Leading zeros; the operand width for zero.
    Clz,
    /// Trailing zeros; the operand width for zero.
    Ctz,
    Popcnt,
    /// Reverse the bytes.
    Bswap,
    /// Reverse the bits.
    Rbit,
}

/// Floating-point element size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Fsz {
    H,
    S,
    D,
}

impl Fsz {
    pub fn bits(self) -> u32 {
        match self {
            Self::H => 16,
            Self::S => 32,
            Self::D => 64,
        }
    }

    /// Bits of positive infinity, which are also the mask of the exponent.
    pub fn infinity(self) -> u64 {
        match self {
            Self::H => 0x7c00,
            Self::S => 0x7f80_0000,
            Self::D => 0x7ff0_0000_0000_0000,
        }
    }

    /// Bits of the smallest normal number, which are also the unit of the
    /// exponent.
    pub fn least_normal(self) -> u64 {
        self.infinity() & self.infinity().wrapping_neg()
    }

    /// Digits of the significand of a normal number.
    pub fn digits(self) -> u32 {
        match self {
            Self::H => 11,
            Self::S => 24,
            Self::D => 53,
        }
    }

    /// The smallest normal number and the smallest power of two above all
    /// numbers, as the bits of a binary64 number.
    pub fn range_in_double(self) -> [u64; 2] {
        // Both exponent fields have the bias of their format.
        let field = |exponent: i64| ((exponent + 1023) as u64) << 52;
        let largest = 1 << (self.bits() - self.digits() - 1);
        [field(2 - largest), field(largest)]
    }

    /// Bits of the canonical NaN.
    pub fn canonical_nan(self) -> u64 {
        match self {
            Self::H => 0x7e00,
            Self::S => 0x7fc0_0000,
            Self::D => 0x7ff8_0000_0000_0000,
        }
    }
}

/// Two-operand floating-point operation in the current host rounding mode.
/// `Min` and `Max` order -0 below +0 and require operands that are not NaN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Farith {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

/// Floating-point comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Fcmp {
    Eq,
    Lt,
    Le,
}

/// Direction used when rounding to an integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Round {
    /// The rounding mode the host floating-point environment selects.
    Current,
    Nearest,
    Zero,
    Down,
    Up,
    /// Ties away from zero.
    Away,
}

/// Atomic read-modify-write operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Amo {
    Add,
    And,
    Or,
    Xor,
    Swap,
    Max,
    Min,
    Umax,
    Umin,
}

/// AES round function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum AesRound {
    /// ShiftRows, SubBytes and MixColumns.
    Encrypt,
    EncryptLast,
    /// InvShiftRows, InvSubBytes and InvMixColumns.
    Decrypt,
    DecryptLast,
}

/// Lanewise SIMD operation on 16-byte registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) enum Lane {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    AndNot,
    MinU,
    MinS,
    MaxU,
    MaxS,
    /// All ones in lanes where the operands are equal.
    CmpEq,
    /// All ones in lanes where the first operand is greater, signed.
    CmpGtS,
    /// All ones in lanes where the first operand is greater, unsigned.
    CmpGtU,
}

/// Host-specific code emission.
pub(in crate::lower::cross::riscv) trait Masm: Sized {
    /// Pointer to the guest state. Preserved by calls.
    const STATE: Gpr;
    /// Frame base used with the slot offsets of the region frame.
    const FRAME: Gpr;
    /// Scratch registers for the region compiler. Never allocated. `T0` and
    /// `T1` receive the two results of a call. Shifts by a register and
    /// divisions may change `T1` and `T2`.
    const T0: Gpr;
    const T1: Gpr;
    const T2: Gpr;
    /// Private scratch register that [`Self::mov`] leaves alone.
    const SPARE: Gpr;
    /// Allocatable registers a call preserves.
    const SAVED: &'static [Gpr];
    /// Allocatable registers a call may change.
    const VOLATILE: &'static [Gpr];
    /// Integer argument registers in order.
    const ARGS: &'static [Gpr];
    /// Scratch SIMD registers for the region compiler. Never allocated.
    const V0: Simd;
    const V1: Simd;
    const V2: Simd;
    const V3: Simd;
    /// Allocatable SIMD registers, in order of preference for scalar values.
    const SIMD: &'static [Simd];
    /// Stack that [`Self::save_host`] takes.
    const SAVED_BYTES: usize;
    /// Whether operations return the canonical NaN after
    /// [`Self::float_prepare`]. The NaNs of the other hosts are quiet, but have
    /// to be replaced.
    const CANONICAL_NANS: bool;
    /// Whether the sticky underflow flag describes results before rounding. It
    /// then is one flag too many for a result that rounding raises to the
    /// smallest normal number, so generated code adds an underflow to `fflags`
    /// itself. The flag of the other hosts is the one of RISC-V.
    const EARLY_UNDERFLOW: bool;
    /// Whether adding the lanes of a register takes less time than moving one
    /// bit of each lane to a general-purpose register and back. The other lanes
    /// of the sum are 0 then.
    const ADDS_LANES: bool;
    /// Whether a comparison has room for an immediate of 32 bits.
    const LONG_IMMEDIATES: bool;

    fn new_label(&mut self) -> Label;
    fn bind(&mut self, label: Label);
    /// Resolve every branch and return the code.
    fn finish(&mut self) -> Result<Vec<u8>, LowerError>;
    /// Code offset of a bound label.
    fn offset_of(&self, label: Label) -> usize;

    /// Save every register of the host that a region can use and that a function
    /// has to preserve, and move the entry argument to `STATE`. The registers
    /// stay saved while regions continue in each other.
    fn save_host(&mut self);
    /// Undo [`Self::save_host`] and return to the caller.
    fn restore_host(&mut self);
    /// Create the frame of a region after [`Self::save_host`]. `size` counts the
    /// slots addressed from `FRAME`. Touches the frame every
    /// [`STACK_PROBE_BYTES`].
    fn allocate_frame(&mut self, size: u32);
    fn release_frame(&mut self, size: u32);
    fn jump_register(&mut self, target: Gpr);
    /// Load the host address of `label` for [`Self::jump_register`].
    fn label_address(&mut self, dst: Gpr, label: Label);

    fn jump(&mut self, target: Label);
    /// Jump to `target` so that the host expects a return to the next instruction.
    fn call(&mut self, target: Label);
    /// Return to the place behind a [`Self::call`] that `places` has for the guest
    /// address in `address`, which is not a private register. Falls through when
    /// it has none or its label is not bound in the end. Can change `T1`.
    fn return_to(&mut self, address: Gpr, places: &[(u64, Label)]);
    fn jump_if(&mut self, cc: Cc, target: Label);
    /// Branch when the low 32 bits of `[address]` are not zero.
    fn jump_if_word(&mut self, address: Gpr, target: Label);
    /// Branch when the 8 bytes at `STATE + offset` are zero (`Cc::Eq`) or not
    /// (`Cc::Ne`). Only changes registers private to the host.
    fn jump_if_state(&mut self, cc: Cc, offset: i32, target: Label);
    /// Call the function whose address is stored at `STATE + offset`.
    fn call_state(&mut self, offset: i32);

    fn mov(&mut self, dst: Gpr, src: Gpr);
    fn mov_w(&mut self, wide: bool, dst: Gpr, src: Gpr);
    /// Does not change the condition flags.
    fn imm(&mut self, dst: Gpr, value: u64);
    fn alu(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, b: Gpr);
    fn alu_imm(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, value: i64);
    /// `dst = a + (b << shift)` with `shift` in 1..=3 on 64 bits.
    fn add_shifted(&mut self, dst: Gpr, a: Gpr, b: Gpr, shift: u32);
    /// `dst = a op (b shifted by amount)` with `amount` from 1 to the number of
    /// bits less one. `a` is not `T1`, which the default form may overwrite.
    /// `Add` and `Sub` do not take a rotate.
    #[allow(clippy::too_many_arguments)]
    fn alu_shifted(
        &mut self,
        op: Alu,
        wide: bool,
        dst: Gpr,
        a: Gpr,
        b: Gpr,
        shift: Shift,
        amount: u32,
    ) {
        let commutes = matches!(op, Alu::Add | Alu::And | Alu::Or | Alu::Xor);
        if op == Alu::Add && wide && shift == Shift::Shl && amount <= 3 {
            self.add_shifted(dst, a, b, amount);
        } else if commutes && dst != a {
            self.shift_imm(shift, wide, dst, b, amount);
            self.alu(op, wide, dst, dst, a);
        } else {
            self.shift_imm(shift, wide, Self::T1, b, amount);
            self.alu(op, wide, dst, a, Self::T1);
        }
    }
    /// Add without changing the condition flags.
    fn add_keep_flags(&mut self, dst: Gpr, a: Gpr, value: i32);
    /// `dst = a - value` and flags of the unsigned comparison of `a` with it.
    fn sub_compare(&mut self, dst: Gpr, a: Gpr, value: u32);
    fn shift(&mut self, op: Shift, wide: bool, dst: Gpr, a: Gpr, amount: Gpr);
    fn shift_imm(&mut self, op: Shift, wide: bool, dst: Gpr, a: Gpr, amount: u32);
    /// Extend the low `bits` bits of `src` to 64 bits.
    fn extend(&mut self, dst: Gpr, src: Gpr, bits: u32, signed: bool);
    fn unary(&mut self, op: Unary, wide: bool, dst: Gpr, src: Gpr);
    fn mul(&mut self, wide: bool, dst: Gpr, a: Gpr, b: Gpr);
    /// High 64 bits of a 64-by-64-bit product.
    fn mul_high(&mut self, signed: bool, dst: Gpr, a: Gpr, b: Gpr);
    /// Quotient in `T0` and remainder in `T1`. A register whose result is not
    /// among `results` has an unspecified value. A division by zero has a
    /// quotient with all bits set and the remainder `a`, and `MIN / -1` has the
    /// quotient `MIN` and the remainder 0. `a` may be `T0` and `b` may be `T2`.
    fn div(&mut self, signed: bool, wide: bool, results: DivResults, a: Gpr, b: Gpr);
    fn cmp(&mut self, wide: bool, a: Gpr, b: Gpr);
    fn cmp_imm(&mut self, wide: bool, a: Gpr, value: i64);
    /// Set `Ne` when `a & value` is not zero.
    fn test_imm(&mut self, a: Gpr, value: u64);
    /// `dst = cc ? 1 : 0` without changing the condition flags.
    fn set(&mut self, cc: Cc, dst: Gpr);
    /// `dst = cc ? a : b` without changing the condition flags.
    fn select(&mut self, cc: Cc, dst: Gpr, a: Gpr, b: Gpr);

    /// Load `size` bytes from `base + offset` and extend to 64 bits. Loads and
    /// stores do not change the condition flags.
    fn load(&mut self, dst: Gpr, base: Gpr, offset: i32, size: u32, signed: bool);
    fn store(&mut self, src: Gpr, base: Gpr, offset: i32, size: u32);
    /// Load from `base + index`.
    fn load_indexed(&mut self, dst: Gpr, base: Gpr, index: Gpr, size: u32, signed: bool);
    fn store_indexed(&mut self, src: Gpr, base: Gpr, index: Gpr, size: u32);
    /// Translate the `size`-byte access at `address` through the fast TLB at
    /// `table`. Branches to `miss` when the page is absent or the access
    /// crosses it. Returns the register holding the host addend; it is a
    /// private scratch register that stays valid until the next operation
    /// other than an indexed access, a move, a comparison or an access to
    /// `STATE`. Changes `T1`, which may be the table.
    fn probe_tlb(&mut self, table: Gpr, address: Gpr, size: u32, miss: Label) -> Gpr;
    /// The same with the recent page at `table + entry`, see
    /// [`RecentPages`](crate::abi::recent_pages::RecentPages). Branches to `other`
    /// when the access is in another page or does not have natural alignment.
    fn probe_recent_page(
        &mut self,
        table: Gpr,
        entry: i32,
        address: Gpr,
        size: u32,
        other: Label,
    ) -> Gpr;
    /// [`Self::probe_recent_page`] for `span` bytes with any alignment.
    fn probe_recent_range(
        &mut self,
        table: Gpr,
        entry: i32,
        address: Gpr,
        span: u32,
        other: Label,
    ) -> Gpr;
    /// Put the page that [`Self::probe_tlb`] has just found for `address` into
    /// the entry of a recent page. Only accesses to `STATE` and comparisons may be in
    /// between. The host addend stays where it is.
    fn keep_recent_page(&mut self, table: Gpr, entry: i32, address: Gpr);
    /// Decrement the doubleword at `STATE + offset` and branch to `zero` when it is
    /// 0. The host addend of the last probe stays where it is.
    fn count_down(&mut self, offset: i32, zero: Label);

    /// Full barrier.
    fn fence(&mut self);
    /// Order the loads before this point before every later access if `loads`,
    /// and the stores before this point before every later store if `stores`.
    fn partial_fence(&mut self, loads: bool, stores: bool);
    /// Tell the host that the thread waits in a loop, as `std::hint::spin_loop`
    /// does.
    fn spin_hint(&mut self);
    /// Atomically update the naturally aligned value at `address`, returning
    /// the old value zero-extended. Sequentially consistent.
    fn amo(&mut self, op: Amo, size: u32, old: Gpr, address: Gpr, operand: Gpr);
    /// Atomically store `new` at the naturally aligned `address` if the value
    /// there equals the zero-extended `T0`. Leaves the old value zero-extended
    /// in `T0` and sets the flags to [`Cc::Eq`] if the store happened.
    /// Sequentially consistent.
    fn compare_and_swap(&mut self, size: u32, address: Gpr, new: Gpr);
    /// Whether the host has `compare_and_swap_pair`.
    fn has_pair_swap(&self) -> bool;
    /// The same for the 16 bytes at `T2`, the address of which is a multiple of
    /// 16. They are compared with `T0` and `T1` and replaced by the 8 bytes at
    /// offset `low` of the frame and those in `SPARE`. Leaves the old value in
    /// `T0` and `T1`.
    fn compare_and_swap_pair(&mut self, low: i32);

    fn has_carryless(&self) -> bool;
    /// Low or high 64 bits of the carry-less product of two 64-bit values.
    fn carryless(&mut self, high: bool, dst: Gpr, a: Gpr, b: Gpr);
    fn has_permute(&self) -> bool;
    /// Byte `i` of `dst` is byte `index[i]` of `table`, or 0 above index 7.
    fn permute_bytes(&mut self, dst: Gpr, table: Gpr, index: Gpr);
    /// The same on 16 nibbles.
    fn permute_nibbles(&mut self, dst: Gpr, table: Gpr, index: Gpr);
    fn has_aes(&self) -> bool;
    /// Low 64 bits of an AES round of the state `high:low` with a zero key.
    fn aes_round(&mut self, round: AesRound, dst: Gpr, low: Gpr, high: Gpr);
    /// Apply InvMixColumns to both 32-bit columns.
    fn aes_inverse_mix(&mut self, dst: Gpr, src: Gpr);
    /// Apply the AES S-box to the four low bytes.
    fn aes_sub_word(&mut self, dst: Gpr, src: Gpr);
    /// Apply the S-box or its inverse to a zero-extended byte. With `mix` the
    /// result is the (inverse) MixColumns image of the column `(s, 0, 0, 0)`.
    fn aes_sub_byte(&mut self, inverse: bool, mix: bool, dst: Gpr, src: Gpr);

    fn fmov(&mut self, dst: Simd, src: Simd);
    /// Copy all 128 bits.
    fn vmov(&mut self, dst: Simd, src: Simd);
    fn fmov_from_gpr(&mut self, wide: bool, dst: Simd, src: Gpr);
    /// The upper half of `dst` is zero when `wide` is false.
    fn fmov_to_gpr(&mut self, wide: bool, dst: Gpr, src: Simd);
    /// Load 2, 4, 8 or 16 bytes and clear the rest of the register.
    fn fload(&mut self, dst: Simd, base: Gpr, offset: i32, size: u32);
    fn fstore(&mut self, src: Simd, base: Gpr, offset: i32, size: u32);
    fn fload_indexed(&mut self, dst: Simd, base: Gpr, index: Gpr, size: u32);
    /// Changes `T1`, which is neither `base` nor `index`.
    fn fstore_indexed(&mut self, src: Simd, base: Gpr, index: Gpr, size: u32);

    fn has_fma(&self) -> bool;
    fn farith(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd);
    /// Minimum or maximum that prefers a number to a quiet NaN. The result is a
    /// NaN if both operands are or one is a signaling NaN. Serves hosts with
    /// [`Self::CANONICAL_NANS`].
    fn fextremum(&mut self, _op: Farith, _size: Fsz, _dst: Simd, _a: Simd, _b: Simd) {}
    fn fsqrt(&mut self, size: Fsz, dst: Simd, a: Simd);
    /// `dst = ±(a * b) ± c` rounded once.
    #[allow(clippy::too_many_arguments)]
    fn fma(
        &mut self,
        size: Fsz,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    );
    /// Raise invalid when one factor is an infinity and the other one zero. A
    /// host without [`Self::CANONICAL_NANS`] does not do that in
    /// [`Self::fma`] if the addend is a quiet NaN. Changes `scratch`.
    fn raise_invalid_product(&mut self, _size: Fsz, _a: Simd, _b: Simd, _scratch: Simd) {}
    /// Branch when either operand is a NaN. A signaling one raises invalid.
    fn jump_if_nan(&mut self, size: Fsz, a: Simd, b: Simd, target: Label);
    /// Branch when the result of an operation is a NaN. Serves hosts without
    /// [`Self::CANONICAL_NANS`].
    fn jump_if_nan_result(&mut self, _size: Fsz, _value: Simd, _target: Label) {}
    /// Compare two operands. The result is 0 for a NaN. A quiet NaN raises
    /// invalid only with `signaling`.
    fn fcmp_set(&mut self, op: Fcmp, signaling: bool, size: Fsz, dst: Gpr, a: Simd, b: Simd);
    /// Branch when the magnitude of `value` is at most the smallest normal
    /// number. A few numbers above it may branch as well. `least` holds
    /// [`LEAST_NORMALS`] if a register is available for it. Serves hosts with
    /// [`Self::EARLY_UNDERFLOW`].
    fn jump_if_tiny(&mut self, _size: Fsz, _value: Simd, _least: Option<Simd>, _target: Label) {}
    /// Convert between floating-point sizes in the current rounding mode.
    fn fconvert(&mut self, dst_size: Fsz, dst: Simd, src_size: Fsz, src: Simd);
    /// Convert an integer in the current rounding mode.
    fn int_to_float(&mut self, signed: bool, wide: bool, size: Fsz, dst: Simd, src: Gpr);
    /// Round to an integral value of the same size, which keeps the sign of a
    /// zero. A NaN stays one. `dst` differs from `src`. The inexact flag is
    /// raised only when `inexact` is set.
    fn round_to_integral(&mut self, round: Round, inexact: bool, size: Fsz, dst: Simd, src: Simd);
    /// Convert to an integer, zero-extending a 32-bit result. Branches to
    /// `invalid` unless the host converts the source by the rules of RISC-V.
    /// The flags are then unchanged or already the correct ones. Changes `V3`
    /// for a binary16 source.
    #[allow(clippy::too_many_arguments)]
    fn float_to_int(
        &mut self,
        round: Round,
        signed: bool,
        wide: bool,
        dst: Gpr,
        size: Fsz,
        src: Simd,
        invalid: Label,
    );
    /// Complete a conversion that branched to `invalid`. A NaN converts to the
    /// largest integer.
    fn special_float_to_int(
        &mut self,
        round: Round,
        signed: bool,
        wide: bool,
        dst: Gpr,
        size: Fsz,
        src: Simd,
    );
    /// Whether [`Self::double_to_word`] is available.
    fn has_modular_conversion(&self) -> bool {
        false
    }
    /// `dst` = the low 32 bits of the integral part of a binary64 number, or 0
    /// for a NaN or an infinity. Raises the flags of a conversion that saturates.
    fn double_to_word(&mut self, _dst: Gpr, _src: Simd) {}
    /// Combine the magnitude of `a` with the sign of `b`, inverted when
    /// `invert` is set, or with the product of both signs when `xor` is set.
    /// `dst` can be one of the operands.
    fn fsign(&mut self, size: Fsz, invert: bool, xor: bool, dst: Simd, a: Simd, b: Simd);

    /// Select rounding mode `frm` (a register holding 0..=3). Changes `T0..T2`.
    fn float_enter(&mut self, frm: Gpr);

    // The remaining operations on the environment only change registers private
    // to the host. None of them carries a sticky underflow flag of a host with
    // `EARLY_UNDERFLOW` into `fflags` or across a call.

    /// Round to nearest, as host code expects. The sticky flags remain.
    fn float_leave(&mut self);
    /// Store the rounding mode and the sticky flags in 8 bytes of the frame and
    /// select the environment host code expects.
    fn float_suspend(&mut self, offset: i32);
    /// Restore the rounding mode and the sticky flags in the frame.
    fn float_resume(&mut self, offset: i32);
    /// Begin to collect the flags of the guest, whose `fflags` are given, until
    /// the entry function of the runtime returns. The host rounds to nearest.
    /// With [`Self::CANONICAL_NANS`] operations return these from now on.
    fn float_prepare(&mut self, fflags: Gpr);
    /// Add the sticky flags to the `fflags` in `dst`.
    fn float_merge_flags(&mut self, dst: Gpr);
    /// Clear the sticky flags when `fflags` lacks one of them.
    fn float_drop_flags(&mut self, fflags: Gpr);
    /// Store the sticky flags in 4 bytes of the frame.
    fn float_save_flags(&mut self, offset: i32);
    /// Restore the sticky flags in the frame.
    fn float_restore_flags(&mut self, offset: i32);
    /// Branch when the sticky underflow flag is clear. This and the next
    /// operation serve hosts with [`Self::EARLY_UNDERFLOW`].
    fn jump_unless_underflow(&mut self, _target: Label) {}
    /// Clear the sticky underflow flag.
    fn float_drop_underflow(&mut self) {}

    /// Whether the lane operations below are available.
    fn has_vectors(&self) -> bool;
    /// Every lane operation accepts any aliasing of its operands.
    fn lanes(&mut self, op: Lane, bits: u32, dst: Simd, a: Simd, b: Simd);
    /// `dst = c + a * b`, or `c - a * b` when `subtract` is set.
    #[allow(clippy::too_many_arguments)]
    fn lanes_mul_add(&mut self, subtract: bool, bits: u32, dst: Simd, a: Simd, b: Simd, c: Simd);
    /// Shift by an amount below the lane width.
    fn lanes_shift_imm(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, amount: u32);
    /// Shift by per-lane amounts, which are masked to the lane width.
    fn lanes_shift(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, b: Simd);
    /// Sum or difference limited to the signed or unsigned range of a lane.
    #[allow(clippy::too_many_arguments)]
    fn lanes_saturating(
        &mut self,
        subtract: bool,
        signed: bool,
        bits: u32,
        dst: Simd,
        a: Simd,
        b: Simd,
    );
    /// Byte `i` of `dst` is byte `index[i]` of `table`, or 0 above index 15.
    fn table_bytes(&mut self, dst: Simd, table: Simd, index: Simd);
    /// Full products of the low (`high == false`) or high half of the lanes.
    fn widen_mul(&mut self, bits: u32, signed: bool, high: bool, dst: Simd, a: Simd, b: Simd);
    /// Add the products of the four bytes in every 32-bit lane to the lane of
    /// `dst`. `signed` describes the bytes of `a` and `b`, which differ from
    /// `dst`.
    fn dot_bytes(&mut self, signed: [bool; 2], dst: Simd, a: Simd, b: Simd);
    fn splat_gpr(&mut self, bits: u32, dst: Simd, src: Gpr);
    /// Repeat the lowest lane.
    fn splat_lane(&mut self, bits: u32, dst: Simd, src: Simd);
    /// Repeat the low `bits` bits of `value`.
    fn splat_constant(&mut self, bits: u32, dst: Simd, value: u64);
    fn vzero(&mut self, dst: Simd);
    /// `dst = mask ? a : b` for each bit. `dst` may name any operand.
    fn vselect(&mut self, dst: Simd, mask: Simd, a: Simd, b: Simd);
    /// Gather one bit per lane into the low bits of `dst`. Every lane is all
    /// ones or all zeros.
    fn lane_mask_to_gpr(&mut self, bits: u32, dst: Gpr, src: Simd);
    /// Set lane `i` to all ones when bit `first + i` of `src` is set. These bits
    /// are among the lowest `bits` bits of `src`, or `first` is 0 for bytes.
    fn lane_mask_from_gpr(&mut self, bits: u32, dst: Simd, src: Gpr, first: u32);
    /// [`Self::lane_mask_from_gpr`] for bits in a SIMD register, but not for
    /// bytes.
    fn lane_mask_from_bits(&mut self, bits: u32, dst: Simd, src: Simd, first: u32);
    /// Lane `i` of `dst` = bit `first + i`, one of the lowest `bits` bits.
    fn load_lane_weights(&mut self, bits: u32, dst: Simd, first: u32);
    /// Widen the low (`high == false`) or high half of the lanes to twice
    /// `bits`.
    fn widen(&mut self, bits: u32, signed: bool, high: bool, dst: Simd, src: Simd);
    /// Truncate the lanes of `low` and `high` from twice `bits` to `bits`.
    fn narrow(&mut self, bits: u32, dst: Simd, low: Simd, high: Simd);
    /// Concatenate `high:low` and take 16 bytes starting at byte `amount`.
    fn extract_bytes(&mut self, dst: Simd, low: Simd, high: Simd, amount: u32);
    /// Add all lanes; the sum is in the lowest lane of `dst`.
    fn reduce_add(&mut self, bits: u32, dst: Simd, src: Simd);
    /// Replace the lowest lane of `dst` with the lowest lane of `src`.
    fn insert_low(&mut self, bits: u32, dst: Simd, src: Simd);
    /// Lane `lane`, zero-extended.
    fn extract_lane(&mut self, bits: u32, dst: Gpr, src: Simd, lane: u32);
    /// Replace lane `lane` with the low bits of `src`.
    fn insert_lane(&mut self, bits: u32, dst: Simd, lane: u32, src: Gpr);

    /// Operands and environment follow [`Self::farith`].
    fn float_lanes(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd);
    fn float_lanes_sqrt(&mut self, size: Fsz, dst: Simd, a: Simd);
    #[allow(clippy::too_many_arguments)]
    fn float_lanes_fma(
        &mut self,
        size: Fsz,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    );
    /// Convert the low or high half of the lanes from `from`, which is not
    /// binary64, to the format of twice the size.
    fn float_widen(&mut self, from: Fsz, high: bool, dst: Simd, src: Simd);
    /// Convert the lanes of `low` and `high` from the format of twice the size
    /// to `to`. The result is rounded in the current mode or, with `odd`, has
    /// the lowest bit set when it is inexact. Only binary32 results are rounded
    /// to odd.
    fn float_narrow(&mut self, odd: bool, to: Fsz, dst: Simd, low: Simd, high: Simd);
    /// Convert floating-point lanes to integers of the same size. Branches
    /// to `invalid` unless every lane is a number below [`conversion_limit`],
    /// which keeps its integer within `bits` bits; the host may accept a smaller
    /// range. Changes `scratch`, which differs from `src`.
    ///
    /// A host for which [`Self::converts_all_lanes`] applies never branches:
    /// Numbers out of range become the nearest integer and NaNs the largest one.
    #[allow(clippy::too_many_arguments)]
    fn float_lanes_to_int(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
        invalid: Label,
    );
    fn converts_all_lanes(&self, _round: Round, _signed: bool, _bits: u32, _size: Fsz) -> bool {
        false
    }
    /// Complete a conversion that branched to `invalid` by the rules of
    /// [`Self::converts_all_lanes`].
    #[allow(clippy::too_many_arguments)]
    fn special_float_lanes_to_int(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
    );
    /// Convert integer lanes to floating-point numbers of the same size in the
    /// current rounding mode.
    fn int_lanes_to_float(&mut self, signed: bool, size: Fsz, dst: Simd, src: Simd);
    /// Minimum or maximum by the rules of RISC-V for every operand.
    fn float_lanes_extremum(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd);
    /// All ones in lanes where the comparison holds. NaNs are neither equal to
    /// nor less than anything, and an ordered comparison with one raises
    /// invalid.
    fn float_lanes_compare(&mut self, op: Fcmp, size: Fsz, dst: Simd, a: Simd, b: Simd);
    /// Branch when the magnitude of a lane in one or two registers is at most
    /// the smallest normal number. The host may also send a few numbers above
    /// it. Changes `scratch`. This and the next operation serve hosts with
    /// [`Self::EARLY_UNDERFLOW`].
    fn jump_if_tiny_lanes(&mut self, _size: Fsz, _values: &[Simd], _scratch: Simd, _target: Label) {
    }
    /// Branch when the magnitude of a lane is the smallest normal number.
    /// Changes `scratch`.
    fn jump_if_least_lanes(
        &mut self,
        _size: Fsz,
        _values: &[Simd],
        _scratch: Simd,
        _target: Label,
    ) {
    }
    /// Branch when a lane of either operand is a NaN. A signaling one raises
    /// invalid. Serves hosts without [`Self::CANONICAL_NANS`].
    fn jump_if_nan_lanes(&mut self, _size: Fsz, _a: Simd, _b: Simd, _target: Label) {}
    /// Branch when a lane in one or two registers with results of operations is
    /// a NaN. This and the next two operations serve hosts without
    /// [`Self::CANONICAL_NANS`]. They only change registers private to the
    /// host.
    fn jump_if_nan_results(&mut self, _size: Fsz, _values: &[Simd], _target: Label) {}
    /// Replace every NaN by the canonical one.
    fn canonicalize_lanes(&mut self, _size: Fsz, _value: Simd) {}
    /// [`Self::raise_invalid_product`] for lanes.
    fn raise_invalid_products(&mut self, _size: Fsz, _a: Simd, _b: Simd, _scratch: Simd) {}
}

/// Bound that no rounding mode moves a smaller number past the largest integer
/// of `bits` bits. It applies to magnitudes of signed conversions; operands of
/// unsigned ones are not negative.
pub(in crate::lower::cross::riscv) fn conversion_limit(signed: bool, bits: u32, size: Fsz) -> f64 {
    let limit = 2f64.powi(bits as i32 - i32::from(signed));
    if bits == size.bits() {
        // Every number just below the limit is an integer.
        limit
    } else {
        limit - 1.0
    }
}

/// The low `bits` bits of `value` repeated in 64 bits.
pub(in crate::lower::cross::riscv) fn repeated_lane(bits: u32, value: u64) -> u64 {
    let lane = u64::MAX >> (64 - bits);
    (value & lane) * (u64::MAX / lane)
}

/// Bit `first + i` in lane `i`. The upper eight bytes start with bit `first`
/// again.
pub(in crate::lower::cross::riscv) fn lane_weights(bits: u32, first: u32) -> u128 {
    (0..128 / bits).fold(0, |weights, lane| {
        weights | 1 << (lane * bits + first + lane % bits)
    })
}

/// Constant for [`Masm::jump_if_tiny`].
///
/// The low 16 and 32 bits are the smallest normal numbers of binary16 and
/// binary32. As a binary64 number it exceeds the smallest normal one by less
/// than one part in 2^28.
pub(in crate::lower::cross::riscv) const LEAST_NORMALS: u64 = (1 << 52) | (1 << 23) | (1 << 10);
