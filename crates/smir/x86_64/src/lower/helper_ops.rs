//! Fault-precise helper-backed lowering for x86 cache-control (`CLFLUSH`/
//! `CLFLUSHOPT`/`CLWB`), `CMPXCHG8B`/`CMPXCHG16B`, `FXSAVE`/`FXRSTOR`/`XSAVE*`/
//! `XRSTOR*`, and non-inline x87 control/data operations.

use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_CACHE_CONTROL_FN_OFFSET, X86_GUEST_CMPXCHG8B16B_FN_OFFSET,
    X86_GUEST_RFLAGS_OFFSET, X86_GUEST_STRING_OP_FN_OFFSET, X86_GUEST_X87_OP_FN_OFFSET,
    X86_GUEST_XSAVE_FN_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::ops::{
    OpKind, SmirOp, X86CacheControlKind, X86RepMode, X86StringKind, X86X87ArithmeticDestination,
    X86X87ArithmeticSource, X86X87CompareSource, X86X87Constant, X86X87ControlKind, X86X87DataKind,
    X86X87EnvWidth, X86X87FloatWidth, X86X87IntWidth, X86X87TranscendentalKind, X86XSaveKind,
};
use rax_smir::ir::types::{Address, ArchReg, Condition, MemWidth, OpWidth, VReg, X86Reg};

use super::{X86_64Lowerer, X86Cond, X86Emitter};

// ============================================================================
// Packed helper op-tag codecs (shared by lowerer & X86_64Vcpu callbacks)
// ============================================================================

/// Packed tag for `cache_control_fn(state, addr, kind_tag)`.
pub const X86_CACHE_CONTROL_TAG_CLFLUSH: u64 = 1;
pub const X86_CACHE_CONTROL_TAG_CLFLUSHOPT: u64 = 2;
pub const X86_CACHE_CONTROL_TAG_CLWB: u64 = 3;

/// Packed tag bits for `xsave_fn(state, addr, op_tag)`.
pub const X86_XSAVE_TAG_FXSAVE: u64 = 1;
pub const X86_XSAVE_TAG_FXRSTOR: u64 = 2;
pub const X86_XSAVE_TAG_XSAVE: u64 = 3;
pub const X86_XSAVE_TAG_XSAVEOPT: u64 = 4;
pub const X86_XSAVE_TAG_XSAVEC: u64 = 5;
pub const X86_XSAVE_TAG_XSAVES: u64 = 6;
pub const X86_XSAVE_TAG_XRSTOR: u64 = 7;
pub const X86_XSAVE_TAG_XRSTORS: u64 = 8;
/// XGETBV for ECX = 1, which has no memory operand. The helper stores the
/// result in the slots of RAX and RDX.
pub const X86_XSAVE_TAG_XGETBV: u64 = 9;
pub const X86_XSAVE_TAG_REX_W_BIT: u64 = 1 << 8;

/// Decoded x87 operation passed across `x87_op_fn(state, addr, op_tag, st_fop, guest_pc)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X87HelperOp {
    Control(X86X87ControlKind),
    Data {
        kind: X86X87DataKind,
        has_addr: bool,
    },
}

const X87_TAG_IS_DATA_BIT: u64 = 1 << 63;
const X87_TAG_HAS_ADDR_BIT: u64 = 1 << 62;

fn encode_env_width(w: X86X87EnvWidth) -> u64 {
    match w {
        X86X87EnvWidth::W16 => 0,
        X86X87EnvWidth::W32 => 1,
    }
}

fn decode_env_width(v: u64) -> Option<X86X87EnvWidth> {
    match v {
        0 => Some(X86X87EnvWidth::W16),
        1 => Some(X86X87EnvWidth::W32),
        _ => None,
    }
}

fn encode_arith_source(s: X86X87ArithmeticSource) -> u64 {
    match s {
        X86X87ArithmeticSource::Register => 0,
        X86X87ArithmeticSource::Single => 1,
        X86X87ArithmeticSource::Double => 2,
        X86X87ArithmeticSource::Int16 => 3,
        X86X87ArithmeticSource::Int32 => 4,
    }
}

fn decode_arith_source(v: u64) -> Option<X86X87ArithmeticSource> {
    match v {
        0 => Some(X86X87ArithmeticSource::Register),
        1 => Some(X86X87ArithmeticSource::Single),
        2 => Some(X86X87ArithmeticSource::Double),
        3 => Some(X86X87ArithmeticSource::Int16),
        4 => Some(X86X87ArithmeticSource::Int32),
        _ => None,
    }
}

fn encode_cmp_source(s: X86X87CompareSource) -> u64 {
    match s {
        X86X87CompareSource::Register => 0,
        X86X87CompareSource::Single => 1,
        X86X87CompareSource::Double => 2,
        X86X87CompareSource::Int16 => 3,
        X86X87CompareSource::Int32 => 4,
    }
}

fn decode_cmp_source(v: u64) -> Option<X86X87CompareSource> {
    match v {
        0 => Some(X86X87CompareSource::Register),
        1 => Some(X86X87CompareSource::Single),
        2 => Some(X86X87CompareSource::Double),
        3 => Some(X86X87CompareSource::Int16),
        4 => Some(X86X87CompareSource::Int32),
        _ => None,
    }
}

fn encode_constant(c: X86X87Constant) -> u64 {
    match c {
        X86X87Constant::One => 0,
        X86X87Constant::Log2Ten => 1,
        X86X87Constant::Log2E => 2,
        X86X87Constant::Pi => 3,
        X86X87Constant::Log10Two => 4,
        X86X87Constant::LnTwo => 5,
        X86X87Constant::Zero => 6,
    }
}

fn decode_constant(v: u64) -> Option<X86X87Constant> {
    match v {
        0 => Some(X86X87Constant::One),
        1 => Some(X86X87Constant::Log2Ten),
        2 => Some(X86X87Constant::Log2E),
        3 => Some(X86X87Constant::Pi),
        4 => Some(X86X87Constant::Log10Two),
        5 => Some(X86X87Constant::LnTwo),
        6 => Some(X86X87Constant::Zero),
        _ => None,
    }
}

fn encode_fcmov_cond(c: Condition) -> Option<u64> {
    match c {
        Condition::Ult => Some(0),
        Condition::Eq => Some(1),
        Condition::Ule => Some(2),
        Condition::Parity => Some(3),
        Condition::Uge => Some(4),
        Condition::Ne => Some(5),
        Condition::Ugt => Some(6),
        Condition::NoParity => Some(7),
        _ => None,
    }
}

fn decode_fcmov_cond(v: u64) -> Option<Condition> {
    match v {
        0 => Some(Condition::Ult),
        1 => Some(Condition::Eq),
        2 => Some(Condition::Ule),
        3 => Some(Condition::Parity),
        4 => Some(Condition::Uge),
        5 => Some(Condition::Ne),
        6 => Some(Condition::Ugt),
        7 => Some(Condition::NoParity),
        _ => None,
    }
}

pub(crate) fn encode_x87_control_tag(kind: X86X87ControlKind) -> Option<u64> {
    let (disc, sub) = match kind {
        X86X87ControlKind::LoadControlWord => (1u64, 0u64),
        X86X87ControlKind::StoreControlWord => (2, 0),
        X86X87ControlKind::StoreStatusWord => (3, 0),
        X86X87ControlKind::LoadEnvironment(w) => (4, encode_env_width(w)),
        X86X87ControlKind::StoreEnvironment(w) => (5, encode_env_width(w)),
        X86X87ControlKind::RestoreState(w) => (6, encode_env_width(w)),
        X86X87ControlKind::SaveState(w) => (7, encode_env_width(w)),
        _ => return None,
    };
    Some(disc | (sub << 8))
}

pub fn encode_x87_data_tag(kind: X86X87DataKind, has_addr: bool) -> Option<u64> {
    let mut tag = X87_TAG_IS_DATA_BIT | if has_addr { X87_TAG_HAS_ADDR_BIT } else { 0 };
    let payload = match kind {
        X86X87DataKind::LoadRegister => 1u64,
        X86X87DataKind::LoadExtended => 2,
        X86X87DataKind::LoadSingle => 3,
        X86X87DataKind::LoadDouble => 4,
        X86X87DataKind::LoadInt16 => 5,
        X86X87DataKind::LoadInt32 => 6,
        X86X87DataKind::LoadInt64 => 7,
        X86X87DataKind::LoadBcd => 8,
        X86X87DataKind::StorePopExtended => 9,
        X86X87DataKind::Exchange => 10,
        X86X87DataKind::LoadConstant(c) => 11 | (encode_constant(c) << 8),
        X86X87DataKind::ConditionalMove(c) => 12 | (encode_fcmov_cond(c)? << 8),
        X86X87DataKind::Examine => 13,
        X86X87DataKind::TestZero => 14,
        X86X87DataKind::RoundInteger => 15,
        X86X87DataKind::Extract => 16,
        X86X87DataKind::Scale => 17,
        X86X87DataKind::SquareRoot => 18,
        X86X87DataKind::Multiply {
            source,
            destination,
            pop,
        } => {
            let dst_bit = u64::from(destination == X86X87ArithmeticDestination::StI);
            19 | (encode_arith_source(source) << 8) | (dst_bit << 16) | (u64::from(pop) << 24)
        }
        X86X87DataKind::AddSubtract {
            source,
            destination,
            pop,
            subtract,
            reverse,
        } => {
            let dst_bit = u64::from(destination == X86X87ArithmeticDestination::StI);
            let flags = u64::from(pop) | (u64::from(subtract) << 1) | (u64::from(reverse) << 2);
            20 | (encode_arith_source(source) << 8) | (dst_bit << 16) | (flags << 24)
        }
        X86X87DataKind::Divide {
            source,
            destination,
            pop,
            reverse,
        } => {
            let dst_bit = u64::from(destination == X86X87ArithmeticDestination::StI);
            let flags = u64::from(pop) | (u64::from(reverse) << 1);
            21 | (encode_arith_source(source) << 8) | (dst_bit << 16) | (flags << 24)
        }
        X86X87DataKind::Remainder { nearest } => 22 | (u64::from(nearest) << 8),
        X86X87DataKind::Compare {
            source,
            unordered,
            pop,
            eflags,
        } => {
            let flags = u64::from(unordered) | (u64::from(eflags) << 1);
            23 | (encode_cmp_source(source) << 8) | (u64::from(pop) << 16) | (flags << 24)
        }
        X86X87DataKind::StoreInteger {
            width,
            pop,
            truncate,
        } => {
            let w = match width {
                X86X87IntWidth::I16 => 0u64,
                X86X87IntWidth::I32 => 1,
                X86X87IntWidth::I64 => 2,
            };
            let flags = u64::from(pop) | (u64::from(truncate) << 1);
            24 | (w << 8) | (flags << 24)
        }
        X86X87DataKind::StoreFloat { width, pop } => {
            let w = match width {
                X86X87FloatWidth::F32 => 0u64,
                X86X87FloatWidth::F64 => 1,
            };
            25 | (w << 8) | (u64::from(pop) << 24)
        }
        X86X87DataKind::StoreBcd => 26,
        X86X87DataKind::Transcendental(t) => match t {
            X86X87TranscendentalKind::Exp2MinusOne => 0x20,
            X86X87TranscendentalKind::YLog2X => 0x21,
            X86X87TranscendentalKind::Tangent => 0x22,
            X86X87TranscendentalKind::Arctangent => 0x23,
            X86X87TranscendentalKind::YLog2Xp1 => 0x24,
            X86X87TranscendentalKind::SineCosine => 0x25,
            X86X87TranscendentalKind::Sine => 0x26,
            X86X87TranscendentalKind::Cosine => 0x27,
        },
        _ => return None,
    };
    tag |= payload;
    Some(tag)
}

pub fn decode_x87_op_tag(tag: u64) -> Option<X87HelperOp> {
    let disc = tag & 0xFF;
    let sub1 = (tag >> 8) & 0xFF;
    let sub2 = (tag >> 16) & 0xFF;
    let flags = (tag >> 24) & 0xFF;
    if tag & X87_TAG_IS_DATA_BIT == 0 {
        let kind = match disc {
            1 => X86X87ControlKind::LoadControlWord,
            2 => X86X87ControlKind::StoreControlWord,
            3 => X86X87ControlKind::StoreStatusWord,
            4 => X86X87ControlKind::LoadEnvironment(decode_env_width(sub1)?),
            5 => X86X87ControlKind::StoreEnvironment(decode_env_width(sub1)?),
            6 => X86X87ControlKind::RestoreState(decode_env_width(sub1)?),
            7 => X86X87ControlKind::SaveState(decode_env_width(sub1)?),
            _ => return None,
        };
        return Some(X87HelperOp::Control(kind));
    }

    let has_addr = (tag & X87_TAG_HAS_ADDR_BIT) != 0;
    let decode_dst = |v: u64| match v {
        0 => Some(X86X87ArithmeticDestination::St0),
        1 => Some(X86X87ArithmeticDestination::StI),
        _ => None,
    };
    let kind = match disc {
        1 => X86X87DataKind::LoadRegister,
        2 => X86X87DataKind::LoadExtended,
        3 => X86X87DataKind::LoadSingle,
        4 => X86X87DataKind::LoadDouble,
        5 => X86X87DataKind::LoadInt16,
        6 => X86X87DataKind::LoadInt32,
        7 => X86X87DataKind::LoadInt64,
        8 => X86X87DataKind::LoadBcd,
        9 => X86X87DataKind::StorePopExtended,
        10 => X86X87DataKind::Exchange,
        11 => X86X87DataKind::LoadConstant(decode_constant(sub1)?),
        12 => X86X87DataKind::ConditionalMove(decode_fcmov_cond(sub1)?),
        13 => X86X87DataKind::Examine,
        14 => X86X87DataKind::TestZero,
        15 => X86X87DataKind::RoundInteger,
        16 => X86X87DataKind::Extract,
        17 => X86X87DataKind::Scale,
        18 => X86X87DataKind::SquareRoot,
        19 => X86X87DataKind::Multiply {
            source: decode_arith_source(sub1)?,
            destination: decode_dst(sub2)?,
            pop: (flags & 1) != 0,
        },
        20 => X86X87DataKind::AddSubtract {
            source: decode_arith_source(sub1)?,
            destination: decode_dst(sub2)?,
            pop: (flags & 1) != 0,
            subtract: (flags & 2) != 0,
            reverse: (flags & 4) != 0,
        },
        21 => X86X87DataKind::Divide {
            source: decode_arith_source(sub1)?,
            destination: decode_dst(sub2)?,
            pop: (flags & 1) != 0,
            reverse: (flags & 2) != 0,
        },
        22 => X86X87DataKind::Remainder { nearest: sub1 != 0 },
        23 => X86X87DataKind::Compare {
            source: decode_cmp_source(sub1)?,
            unordered: (flags & 1) != 0,
            pop: sub2 as u8,
            eflags: (flags & 2) != 0,
        },
        24 => X86X87DataKind::StoreInteger {
            width: match sub1 {
                0 => X86X87IntWidth::I16,
                1 => X86X87IntWidth::I32,
                2 => X86X87IntWidth::I64,
                _ => return None,
            },
            pop: (flags & 1) != 0,
            truncate: (flags & 2) != 0,
        },
        25 => X86X87DataKind::StoreFloat {
            width: match sub1 {
                0 => X86X87FloatWidth::F32,
                1 => X86X87FloatWidth::F64,
                _ => return None,
            },
            pop: (flags & 1) != 0,
        },
        26 => X86X87DataKind::StoreBcd,
        0x20 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::Exp2MinusOne),
        0x21 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::YLog2X),
        0x22 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::Tangent),
        0x23 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::Arctangent),
        0x24 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::YLog2Xp1),
        0x25 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::SineCosine),
        0x26 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::Sine),
        0x27 => X86X87DataKind::Transcendental(X86X87TranscendentalKind::Cosine),
        _ => return None,
    };
    Some(X87HelperOp::Data { kind, has_addr })
}

// ============================================================================
// Shape validators (shared by lowerer & runtime JIT clobber gate)
// ============================================================================

pub(crate) fn x86_cache_control_helper_shape_valid(op: &SmirOp) -> bool {
    op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::X86CacheControl {
                addr,
                kind: X86CacheControlKind::Clflush
                    | X86CacheControlKind::Clflushopt
                    | X86CacheControlKind::Clwb,
            } if addr.is_x86_state_backed_shape()
        )
}

pub(crate) fn x86_cmpxchg8b16b_shape_valid(op: &SmirOp) -> bool {
    if op.x86_hint.is_some() {
        return false;
    }
    let OpKind::X86Cmpxchg8b16b {
        addr,
        compare_lo,
        compare_hi,
        new_lo,
        new_hi,
        dst_lo,
        dst_hi,
        ..
    } = &op.kind
    else {
        return false;
    };
    let is_reg =
        |v: &VReg, expected: X86Reg| matches!(v, VReg::Arch(ArchReg::X86(r)) if *r == expected);
    addr.is_x86_state_backed_shape()
        && is_reg(compare_lo, X86Reg::Rax)
        && is_reg(compare_hi, X86Reg::Rdx)
        && is_reg(new_lo, X86Reg::Rbx)
        && is_reg(new_hi, X86Reg::Rcx)
        && is_reg(dst_lo, X86Reg::Rax)
        && is_reg(dst_hi, X86Reg::Rdx)
}

pub(crate) fn x86_xsave_family_shape_valid(op: &SmirOp) -> bool {
    if op.x86_hint.is_some() {
        return false;
    }
    let is_reg =
        |v: &VReg, expected: X86Reg| matches!(v, VReg::Arch(ArchReg::X86(r)) if *r == expected);
    match &op.kind {
        OpKind::X86FxSave { addr, .. } | OpKind::X86FxRstor { addr, .. } => {
            addr.is_x86_state_backed_shape()
        }
        OpKind::X86XSave {
            addr,
            src_low,
            src_high,
            ..
        }
        | OpKind::X86XRstor {
            addr,
            src_low,
            src_high,
            ..
        } => {
            addr.is_x86_state_backed_shape()
                && is_reg(src_low, X86Reg::Rax)
                && is_reg(src_high, X86Reg::Rdx)
        }
        _ => false,
    }
}

/// Whether `op` is a valid helper-backed x87 operation (non-inline `X86X87Control`
/// with a state-backed memory operand, or non-inline `X86X87Data` including
/// transcendentals, with matching address presence and `st < 8`).
pub(crate) fn x86_x87_helper_shape_valid(op: &SmirOp) -> bool {
    if op.x86_hint.is_some() {
        return false;
    }
    match &op.kind {
        OpKind::X86X87Control { kind, addr } => {
            encode_x87_control_tag(*kind).is_some()
                && addr
                    .as_ref()
                    .is_some_and(Address::is_x86_state_backed_shape)
        }
        OpKind::X86X87Data { kind, addr, st, .. } => {
            if *st >= 8 || encode_x87_data_tag(*kind, addr.is_some()).is_none() {
                return false;
            }
            let needs_addr = match kind {
                X86X87DataKind::LoadExtended
                | X86X87DataKind::LoadSingle
                | X86X87DataKind::LoadDouble
                | X86X87DataKind::LoadInt16
                | X86X87DataKind::LoadInt32
                | X86X87DataKind::LoadInt64
                | X86X87DataKind::LoadBcd
                | X86X87DataKind::StorePopExtended
                | X86X87DataKind::StoreInteger { .. }
                | X86X87DataKind::StoreFloat { .. }
                | X86X87DataKind::StoreBcd => true,
                X86X87DataKind::Multiply { source, .. }
                | X86X87DataKind::AddSubtract { source, .. }
                | X86X87DataKind::Divide { source, .. } => {
                    *source != X86X87ArithmeticSource::Register
                }
                X86X87DataKind::Compare { source, .. } => *source != X86X87CompareSource::Register,
                _ => false,
            };
            match (needs_addr, addr) {
                (true, Some(a)) => a.is_x86_state_backed_shape(),
                (false, None) => true,
                _ => false,
            }
        }
        _ => false,
    }
}

// ============================================================================
// Lowering emitters
// ============================================================================

impl X86_64Lowerer {
    /// Check `[rax + fn_offset] != 0`; if null, zero `rax` and skip the call so
    /// the common failure branch deoptimizes cleanly at `guest_pc` instead of
    /// dereferencing a null pointer on standalone frames.
    fn emit_checked_host_c_helper_call(&mut self, fn_offset: u32) -> Result<(), LowerError> {
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::R11, PhysReg::Rax, fn_offset as i32, OpWidth::W64);
            emitter.emit_test_rr(PhysReg::R11, PhysReg::R11, OpWidth::W64);
        }
        let non_null = self.emit_jcc_placeholder(X86Cond::Ne);
        // Null callback: return 0 to trigger precise deoptimization.
        self.code.emit_bytes(&[0x31, 0xC0]); // xor eax, eax
        self.code.emit_u8(0xE9);
        let skip_call = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(non_null)?;
        self.code.emit_u8(0xFC); // cld: platform ABI requires DF=0
        self.emit_host_c_helper_call(fn_offset);
        self.patch_rel32_to_current(skip_call)?;
        Ok(())
    }

    /// Lower `CLFLUSH`, `CLFLUSHOPT`, or `CLWB` via `cache_control_fn(state, addr, kind_tag)`.
    pub(crate) fn emit_x86_cache_control_helper(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: format!("{:?} requires JIT fault-deoptimization guards", op.kind),
            });
        }
        if !x86_cache_control_helper_shape_valid(op) {
            return Err(LowerError::InvalidOperand {
                op: "X86CacheControl".to_string(),
                operand: "requires unhinted state-backed memory operand".to_string(),
            });
        }
        let OpKind::X86CacheControl { addr, kind } = &op.kind else {
            unreachable!("validated X86CacheControl shape")
        };
        let kind_tag = match kind {
            X86CacheControlKind::Clflush => X86_CACHE_CONTROL_TAG_CLFLUSH,
            X86CacheControlKind::Clflushopt => X86_CACHE_CONTROL_TAG_CLFLUSHOPT,
            X86CacheControlKind::Clwb => X86_CACHE_CONTROL_TAG_CLWB,
            X86CacheControlKind::Cldemote => unreachable!("Cldemote handled inline"),
        };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);
        self.emit_jit_mem_effective_address(addr, false)?;
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rdi, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_ri(PhysReg::Rdx, kind_tag as i64, OpWidth::W32);
        }
        self.emit_checked_host_c_helper_call(X86_GUEST_CACHE_CONTROL_FN_OFFSET as u32)?;

        self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx, [rbp+state_ptr]
        self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax, rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        // Success: serialize memory ordering, restore state and continue.
        self.code.emit_bytes(&[0x0F, 0xAE, 0xF0]); // mfence
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D);
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }

    /// Lower `CMPXCHG8B`/`CMPXCHG16B` via `cmpxchg8b16b_fn(state, addr, flags)`.
    pub(crate) fn emit_x86_cmpxchg8b16b(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: "X86Cmpxchg8b16b requires JIT fault-deoptimization guards".to_string(),
            });
        }
        if !x86_cmpxchg8b16b_shape_valid(op) {
            return Err(LowerError::InvalidOperand {
                op: "X86Cmpxchg8b16b".to_string(),
                operand: "requires architectural RAX/RDX/RBX/RCX operands and state-backed address"
                    .to_string(),
            });
        }
        let OpKind::X86Cmpxchg8b16b {
            addr, wide, locked, ..
        } = &op.kind
        else {
            unreachable!("validated X86Cmpxchg8b16b shape")
        };
        let flags = u64::from(*wide) | (u64::from(*locked) << 1);
        let performed = self.emit_inline_compare_exchange_pair(addr, *wide)?;
        let helper_calls = self.helper_call_count;

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 0, OpWidth::W64);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_RFLAGS_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }
        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);
        self.emit_jit_mem_effective_address(addr, false)?;
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rdi, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_ri(PhysReg::Rdx, flags as i64, OpWidth::W32);
        }
        self.emit_checked_host_c_helper_call(X86_GUEST_CMPXCHG8B16B_FN_OFFSET as u32)?;

        self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx, [rbp+state_ptr]
        self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax, rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        // Commit updated RFLAGS (ZF) and reloaded RAX/RDX from GuestRegs.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rcx,
                X86_GUEST_RFLAGS_OFFSET,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(PhysReg::Rsp, 0, PhysReg::Rdx, OpWidth::W64);
        }
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D);
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(done)?;
        if let Some(performed) = performed {
            self.patch_rel32_to_current(performed)?;
            // Only a miss of the inline form calls the helper.
            self.helper_call_count = helper_calls;
        }
        Ok(())
    }

    /// Lower `FXSAVE`/`FXRSTOR`/`XSAVE*`/`XRSTOR*` via `xsave_fn(state, addr, op_tag)`.
    pub(crate) fn emit_x86_xsave_family(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: format!("{:?} requires JIT fault-deoptimization guards", op.kind),
            });
        }
        if !x86_xsave_family_shape_valid(op) {
            return Err(LowerError::InvalidOperand {
                op: "X86XSaveFamily".to_string(),
                operand: "requires unhinted state-backed address and implicit EDX:EAX mask"
                    .to_string(),
            });
        }
        let (addr, op_tag) = match &op.kind {
            OpKind::X86FxSave { addr, rex_w } => (
                addr,
                X86_XSAVE_TAG_FXSAVE | if *rex_w { X86_XSAVE_TAG_REX_W_BIT } else { 0 },
            ),
            OpKind::X86FxRstor { addr, rex_w } => (
                addr,
                X86_XSAVE_TAG_FXRSTOR | if *rex_w { X86_XSAVE_TAG_REX_W_BIT } else { 0 },
            ),
            OpKind::X86XSave {
                addr, rex_w, kind, ..
            } => {
                let base = match kind {
                    X86XSaveKind::XSave => X86_XSAVE_TAG_XSAVE,
                    X86XSaveKind::XSaveOpt => X86_XSAVE_TAG_XSAVEOPT,
                    X86XSaveKind::XSaveC => X86_XSAVE_TAG_XSAVEC,
                    X86XSaveKind::XSaveS => X86_XSAVE_TAG_XSAVES,
                };
                (
                    addr,
                    base | if *rex_w { X86_XSAVE_TAG_REX_W_BIT } else { 0 },
                )
            }
            OpKind::X86XRstor {
                addr,
                rex_w,
                supervisor,
                ..
            } => {
                let base = if *supervisor {
                    X86_XSAVE_TAG_XRSTORS
                } else {
                    X86_XSAVE_TAG_XRSTOR
                };
                (
                    addr,
                    base | if *rex_w { X86_XSAVE_TAG_REX_W_BIT } else { 0 },
                )
            }
            _ => unreachable!("validated X86XSaveFamily shape"),
        };
        self.emit_x86_xsave_helper_call(Some(addr), op_tag, op.guest_pc)
    }

    /// Call `xsave_fn(state, addr, op_tag)`, where the address is 0 for an
    /// instruction without a memory operand. If the helper refuses the
    /// instruction, the region ends in front of it at `guest_pc`.
    pub(crate) fn emit_x86_xsave_helper_call(
        &mut self,
        addr: Option<&Address>,
        op_tag: u64,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);
        if let Some(addr) = addr {
            self.emit_jit_mem_effective_address(addr, false)?;
        } else {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_ri(PhysReg::Rsi, 0, OpWidth::W32);
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rdi, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_ri(PhysReg::Rdx, op_tag as i64, OpWidth::W32);
        }
        self.emit_checked_host_c_helper_call(X86_GUEST_XSAVE_FN_OFFSET as u32)?;

        self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx, [rbp+state_ptr]
        self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax, rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        // Reload live vector/MMX/MXCSR and GPR state after save/restore.
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D);
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }

    /// Lower helper-backed x87 control/data operations via
    /// `x87_op_fn(state, addr, op_tag, st_fop, guest_pc)`.
    pub(crate) fn emit_x86_x87_helper(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: format!("{:?} requires JIT fault-deoptimization guards", op.kind),
            });
        }
        if !x86_x87_helper_shape_valid(op) {
            return Err(LowerError::UnsupportedOp {
                op: format!("{:?}", op.kind),
            });
        }
        let (addr, op_tag, st_fop) = match &op.kind {
            OpKind::X86X87Control { kind, addr } => (
                addr.as_ref(),
                encode_x87_control_tag(*kind).expect("validated control tag"),
                0u64,
            ),
            OpKind::X86X87Data {
                kind,
                addr,
                st,
                fop,
            } => (
                addr.as_ref(),
                encode_x87_data_tag(*kind, addr.is_some()).expect("validated data tag"),
                u64::from(*st) | (u64::from(*fop) << 8),
            ),
            _ => unreachable!("validated x87 helper shape"),
        };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        // Publish guest RFLAGS so FCMOVcc can evaluate CF/PF/ZF and FCOMI can update RFLAGS.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 0, OpWidth::W64);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_RFLAGS_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }
        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);
        if let Some(mem_addr) = addr {
            self.emit_jit_mem_effective_address(mem_addr, false)?;
        } else {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_ri(PhysReg::Rsi, 0, OpWidth::W32);
        }
        // SysV args: RDI=state, RSI=addr, RDX=op_tag, RCX=st_fop, R8=guest_pc.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rdi, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_ri_imm64(PhysReg::Rdx, op_tag as i64);
            emitter.emit_mov_ri(PhysReg::Rcx, st_fop as i64, OpWidth::W32);
            emitter.emit_mov_ri_imm64(PhysReg::R8, op.guest_pc as i64);
        }
        self.emit_checked_host_c_helper_call(X86_GUEST_X87_OP_FN_OFFSET as u32)?;

        self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx, [rbp+state_ptr]
        self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax, rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        // Commit updated RFLAGS (FCOMI/FUCOMI) and reload state.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rcx,
                X86_GUEST_RFLAGS_OFFSET,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(PhysReg::Rsp, 0, PhysReg::Rdx, OpWidth::W64);
        }
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D);
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }

    /// Lower `OpKind::X86String` (`MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS` + `REP*`)
    /// through `GuestRegs.string_op_fn(state, tag)`.
    pub(crate) fn emit_x86_string_helper(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !self.jit_fault_deopt_guards {
            return Err(LowerError::UnsupportedOp {
                op: "X86String helper requires JIT fault-deoptimization guards".to_string(),
            });
        }
        let Some(tag) = x86_string_helper_tag(op) else {
            return Err(LowerError::InvalidOperand {
                op: "X86String".to_string(),
                operand: "requires unhinted architectural RAX/RCX/RSI/RDI operands".to_string(),
            });
        };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        // Publish live guest RFLAGS (DF + status flags) for string direction & preservation.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 0, OpWidth::W64);
            emitter.emit_mov_mr(
                PhysReg::Rax,
                X86_GUEST_RFLAGS_OFFSET,
                PhysReg::Rdx,
                OpWidth::W64,
            );
        }
        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);
        // SysV args: RDI = state, RSI = tag.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rdi, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_ri(PhysReg::Rsi, tag as i64, OpWidth::W32);
        }
        self.emit_checked_host_c_helper_call(X86_GUEST_STRING_OP_FN_OFFSET as u32)?;

        self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx, [rbp+state_ptr]
        self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax, rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        // Success: reload updated RFLAGS (SCAS/CMPS) + RAX/RCX/RSI/RDI + vector/MMX state.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rcx,
                X86_GUEST_RFLAGS_OFFSET,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(PhysReg::Rsp, 0, PhysReg::Rdx, OpWidth::W64);
        }
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        // Fault / partial-progress / code-page deopt: reload committed progress
        // (RAX/RCX/RSI/RDI) and original flags, then exit at `op.guest_pc`.
        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq (original flags preserved on fault)
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(op.guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }
}

/// Encode `OpKind::X86String` metadata into the packed `tag` passed to
/// `GuestRegs.string_op_fn(state, tag)`.
pub(crate) fn encode_x86_string_tag(
    kind: X86StringKind,
    rep: X86RepMode,
    width: MemWidth,
    address_width: OpWidth,
    src_segment: Option<VReg>,
) -> Option<u64> {
    let kind_bits: u64 = match kind {
        X86StringKind::Movs => 0,
        X86StringKind::Stos => 1,
        X86StringKind::Lods => 2,
        X86StringKind::Scas => 3,
        X86StringKind::Cmps => 4,
    };
    let rep_bits: u64 = match rep {
        X86RepMode::None => 0,
        X86RepMode::Rep => 1,
        X86RepMode::Repe => 2,
        X86RepMode::Repne => 3,
    };
    let width_bits: u64 = match width {
        MemWidth::B1 => 0,
        MemWidth::B2 => 1,
        MemWidth::B4 => 2,
        MemWidth::B8 => 3,
        _ => return None,
    };
    let (addr_bit, addr16_bit): (u64, u64) = match address_width {
        OpWidth::W64 => (0, 0),
        OpWidth::W32 => (1, 0),
        OpWidth::W16 => (0, 1),
        _ => return None,
    };
    let seg_bits: u64 = match src_segment {
        None => 0,
        Some(VReg::Arch(ArchReg::X86(X86Reg::FsBase))) => 1,
        Some(VReg::Arch(ArchReg::X86(X86Reg::GsBase))) => 2,
        Some(VReg::Arch(ArchReg::X86(X86Reg::EsBase))) => 3,
        Some(VReg::Arch(ArchReg::X86(X86Reg::CsBase))) => 4,
        Some(VReg::Arch(ArchReg::X86(X86Reg::SsBase))) => 5,
        Some(VReg::Arch(ArchReg::X86(X86Reg::DsBase))) => 6,
        Some(_) => return None,
    };
    Some(
        kind_bits
            | (rep_bits << 3)
            | (width_bits << 5)
            | (addr_bit << 7)
            | (seg_bits << 8)
            | (addr16_bit << 11),
    )
}

/// Decode the packed `tag` passed to `GuestRegs.string_op_fn(state, tag)`.
pub fn decode_x86_string_tag(
    tag: u64,
) -> Option<(X86StringKind, X86RepMode, MemWidth, OpWidth, Option<u8>)> {
    if tag & !0xFFF != 0 {
        return None;
    }
    let kind = match tag & 0x7 {
        0 => X86StringKind::Movs,
        1 => X86StringKind::Stos,
        2 => X86StringKind::Lods,
        3 => X86StringKind::Scas,
        4 => X86StringKind::Cmps,
        _ => return None,
    };
    let rep = match (tag >> 3) & 0x3 {
        0 => X86RepMode::None,
        1 => X86RepMode::Rep,
        2 => X86RepMode::Repe,
        3 => X86RepMode::Repne,
        _ => return None,
    };
    let width = match (tag >> 5) & 0x3 {
        0 => MemWidth::B1,
        1 => MemWidth::B2,
        2 => MemWidth::B4,
        3 => MemWidth::B8,
        _ => return None,
    };
    let address_width = match ((tag >> 11) & 1, (tag >> 7) & 1) {
        (0, 0) => OpWidth::W64,
        (0, 1) => OpWidth::W32,
        (1, 0) => OpWidth::W16,
        _ => return None,
    };
    let src_seg = match (tag >> 8) & 0x7 {
        0 => None,
        1 => Some(0u8), // FS
        2 => Some(1u8), // GS
        3 => Some(2u8), // ES
        4 => Some(3u8), // CS
        5 => Some(4u8), // SS
        6 => Some(5u8), // DS
        _ => return None,
    };
    Some((kind, rep, width, address_width, src_seg))
}

fn x86_string_helper_tag(op: &SmirOp) -> Option<u64> {
    if op.x86_hint.is_some() {
        return None;
    }
    let OpKind::X86String {
        kind,
        rep,
        accumulator,
        src_index,
        dst_index,
        count,
        src_segment,
        width,
        address_width,
    } = &op.kind
    else {
        return None;
    };
    let is_reg =
        |v: &VReg, expected: X86Reg| matches!(v, VReg::Arch(ArchReg::X86(r)) if *r == expected);
    if !is_reg(accumulator, X86Reg::Rax)
        || !is_reg(src_index, X86Reg::Rsi)
        || !is_reg(dst_index, X86Reg::Rdi)
        || !is_reg(count, X86Reg::Rcx)
    {
        return None;
    }
    encode_x86_string_tag(*kind, *rep, *width, *address_width, *src_segment)
}

pub(crate) fn x86_string_helper_shape_valid(op: &SmirOp) -> bool {
    x86_string_helper_tag(op).is_some()
}
