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
    /// Whether operations set the sticky flags of the host as RISC-V defines
    /// them. The only difference is a result that rounding raises to the
    /// smallest normal number, for which the host may report an underflow. The
    /// other hosts provide the inexact flag.
    const EXACT_FLAGS: bool = false;

    fn new_label(&mut self) -> Label;
    fn bind(&mut self, label: Label);
    /// Resolve every branch and return the code.
    fn finish(&mut self) -> Result<Vec<u8>, LowerError>;
    /// Code offset of a bound label.
    fn offset_of(&self, label: Label) -> usize;

    /// Create the region frame, save `saved` registers and move the entry
    /// argument to `STATE`. `size` counts the slots addressed from `FRAME`.
    /// Touches the frame every [`STACK_PROBE_BYTES`].
    fn prologue(&mut self, size: u32, saved: &[Gpr], saved_simd: &[Simd]);
    /// Undo [`Self::prologue`] without returning.
    fn teardown(&mut self, size: u32, saved: &[Gpr], saved_simd: &[Simd]);
    fn ret(&mut self);
    /// Pass `STATE` as the entry argument and jump to the region at `target`.
    /// The frame has been torn down, so only volatile registers remain valid.
    fn save_state_argument(&mut self);
    fn jump_register(&mut self, target: Gpr);

    fn jump(&mut self, target: Label);
    fn jump_if(&mut self, cc: Cc, target: Label);
    /// Branch when the low 32 bits of `[address]` are not zero.
    fn jump_if_word(&mut self, address: Gpr, target: Label);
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
    /// other than an indexed access. Changes `T1`, which may be the table.
    fn probe_tlb(&mut self, table: Gpr, address: Gpr, size: u32, miss: Label) -> Gpr;

    /// Full barrier.
    fn fence(&mut self);
    /// Order the loads before this point before every later access if `loads`,
    /// and the stores before this point before every later store if `stores`.
    fn partial_fence(&mut self, loads: bool, stores: bool);
    /// Whether the host has `amo` and `compare_and_swap`.
    fn has_atomics(&self) -> bool;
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
    /// Branch when either operand is a NaN.
    fn jump_if_nan(&mut self, size: Fsz, a: Simd, b: Simd, target: Label);
    /// Compare operands that are not NaN.
    fn fcmp_set(&mut self, op: Fcmp, size: Fsz, dst: Gpr, a: Simd, b: Simd);
    /// Branch when `value` is a NaN or its magnitude is at most the smallest
    /// normal number. A host without [`Self::EXACT_FLAGS`] also branches when
    /// the magnitude is at least the largest finite number. A few ordinary
    /// numbers next to these bounds may branch as well. `least` holds
    /// [`LEAST_NORMALS`] if a register is available for it.
    fn jump_unless_ordinary(&mut self, size: Fsz, value: Simd, least: Option<Simd>, target: Label);
    /// Convert between floating-point sizes in the current rounding mode.
    fn fconvert(&mut self, dst_size: Fsz, dst: Simd, src_size: Fsz, src: Simd);
    /// Convert an integer in the current rounding mode.
    fn int_to_float(&mut self, signed: bool, wide: bool, size: Fsz, dst: Simd, src: Gpr);
    /// Round to an integral value of the same size, which keeps the sign of a
    /// zero. The source is not a NaN and `dst` differs from `src`. The inexact
    /// flag is raised only when `inexact` is set.
    fn round_to_integral(&mut self, round: Round, inexact: bool, size: Fsz, dst: Simd, src: Simd);
    /// Convert to an integer, zero-extending a 32-bit result. Branches to
    /// `invalid` when the source is a NaN or the result may be out of range.
    /// Changes `V3` for a binary16 source.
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
    /// Combine the magnitude of `a` with the sign of `b`, inverted when
    /// `invert` is set, or with the product of both signs when `xor` is set.
    fn fsign(&mut self, size: Fsz, invert: bool, xor: bool, dst: Simd, a: Simd, b: Simd);

    /// Select rounding mode `frm` (a register holding 0..=3). A host without
    /// [`Self::EXACT_FLAGS`] also clears the sticky inexact flag. Changes
    /// `T0..T2`.
    fn float_enter(&mut self, frm: Gpr);
    /// Restore the environment host code expects.
    fn float_leave(&mut self);
    /// Store the floating-point environment in 8 bytes of the frame and select
    /// the one host code expects.
    fn float_suspend(&mut self, offset: i32);
    /// Restore the environment in the frame, except for a sticky underflow
    /// flag of a host with [`Self::EXACT_FLAGS`].
    fn float_resume(&mut self, offset: i32);

    /// Add the sticky flags to the `fflags` in `dst`, except for an underflow.
    /// A host without [`Self::EXACT_FLAGS`] adds only the inexact flag.
    fn float_merge_flags(&mut self, dst: Gpr);

    // The remaining operations on the environment serve hosts with
    // `EXACT_FLAGS`. They only change registers private to the host.

    /// Branch when the sticky underflow flag is clear.
    fn jump_unless_underflow(&mut self, _target: Label) {}
    /// Clear the sticky flags when `fflags` lacks one of them.
    fn float_drop_flags(&mut self, _fflags: Gpr) {}
    /// Store the sticky flags in 4 bytes of the frame.
    fn float_save_flags(&mut self, _offset: i32) {}
    /// Restore the sticky flags in the frame, except for an underflow.
    fn float_restore_flags(&mut self, _offset: i32) {}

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
    fn vzero(&mut self, dst: Simd);
    /// `dst = mask ? a : b` for each bit. `dst` may name any operand.
    fn vselect(&mut self, dst: Simd, mask: Simd, a: Simd, b: Simd);
    /// Gather one bit per lane into the low bits of `dst`. Every lane is all
    /// ones or all zeros.
    fn lane_mask_to_gpr(&mut self, bits: u32, dst: Gpr, src: Simd);
    /// Set lane `i` to all ones when bit `i` of `src` is set.
    fn lane_mask_from_gpr(&mut self, bits: u32, dst: Simd, src: Gpr);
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
    /// Convert integer lanes to floating-point numbers of the same size in the
    /// current rounding mode.
    fn int_lanes_to_float(&mut self, signed: bool, size: Fsz, dst: Simd, src: Simd);
    /// All ones in lanes where operands that are not NaN compare true. NaNs are
    /// not equal to anything.
    fn float_lanes_compare(&mut self, op: Fcmp, size: Fsz, dst: Simd, a: Simd, b: Simd);
    /// Branch when a lane of either operand is a NaN. Changes `scratch`. A host
    /// with [`Self::EXACT_FLAGS`] raises no flag for a signaling NaN.
    fn jump_if_nan_lanes(&mut self, size: Fsz, a: Simd, b: Simd, scratch: Simd, target: Label);
    /// Branch unless every lane passes [`Self::jump_unless_ordinary`]. With
    /// `exact_small` lanes of any magnitude below the upper limit pass. The
    /// lanes are results of operations, so none is a signaling NaN. Changes
    /// `scratch`.
    fn jump_unless_ordinary_lanes(
        &mut self,
        size: Fsz,
        exact_small: bool,
        value: Simd,
        scratch: Simd,
        target: Label,
    );
    /// [`Self::jump_unless_ordinary_lanes`] for two registers.
    fn jump_unless_ordinary_pair(
        &mut self,
        size: Fsz,
        exact_small: bool,
        values: [Simd; 2],
        scratch: Simd,
        target: Label,
    );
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

/// Constant for [`Masm::jump_unless_ordinary`].
///
/// The low 16 and 32 bits are the smallest normal numbers of binary16 and
/// binary32. As a binary64 number it exceeds the smallest normal one by less
/// than one part in 2^28.
pub(in crate::lower::cross::riscv) const LEAST_NORMALS: u64 = (1 << 52) | (1 << 23) | (1 << 10);
