//! Decoded Hexagon instructions and their operands.

use super::{GuestTransfer, SupervisorTransfer, SystemOperation};
use crate::opcode::{DecodedOp, Opcode};

#[derive(Clone, Copy, Debug)]
pub struct PredCond {
    pub pred: u8,
    pub sense: bool,
    pub pred_new: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemWidth {
    Byte,
    Half,
    Word,
    Double,
}

#[derive(Clone, Copy, Debug)]
pub enum MemSign {
    Signed,
    Unsigned,
}

/// Splice byte count `N` for `Vsplice` (`vspliceb`): an immediate `#u3` or the
/// low 3 bits of a predicate `Pu`.
#[derive(Clone, Copy, Debug)]
pub enum SpliceAmount {
    Imm(u8),
    Pred(u8),
}

#[derive(Clone, Copy, Debug)]
pub enum AddrMode {
    Offset {
        base: u8,
        offset: i32,
    },
    PostIncImm {
        base: u8,
        offset: i32,
    },
    GpOffset {
        offset: i32,
    },
    Abs {
        addr: u32,
    },
    /// `memX(Rx++Mu)` — post-increment the base by the M register (M0 or M1
    /// selected by `modsel`; the raw M value is added, not the I-field).
    PostIncReg {
        base: u8,
        modsel: u8,
    },
    /// `memX(Rx++Mu:brev)` — the effective address is the bit-reversed base;
    /// the base is then post-incremented by the M register.
    PostIncBrev {
        base: u8,
        modsel: u8,
    },
    /// `memX(Rx++#s4:N:circ(Mu))` — circular post-increment by an immediate.
    /// `incr` is the (already scaled) byte increment; the buffer length/K come
    /// from M[modsel] and the base wraps within [CS[modsel], CS+length).
    PostIncCircImm {
        base: u8,
        modsel: u8,
        incr: i32,
    },
    /// `memX(Rx++I:circ(Mu))` — circular post-increment by register. The
    /// increment is the I field of M[modsel] (`fREAD_IREG`), shifted by the
    /// access size, applied with the same circular wrap.
    PostIncCircReg {
        base: u8,
        modsel: u8,
        shift: u8,
    },
    /// `memX(Rs+Ru<<#u2)` — register-offset addressing (`S4_*_rr`). The
    /// effective address is `Rs + (Ru << shift)`.
    RegScaled {
        base: u8,
        index: u8,
        shift: u8,
    },
    /// `memX(Re=##U6)` — absolute-set addressing (`L4_*_ap`). The effective
    /// address is the constant-extended `addr`; in addition the address
    /// register `areg` (Re) is written with that same absolute address.
    AbsSet {
        areg: u8,
        addr: u32,
    },
    /// `memX(Ru<<#u2+##U6)` — scaled-index absolute addressing (`L4_*_ur`).
    /// The effective address is `addr + (Ru << shift)` with `addr` the
    /// constant-extended literal.
    IndexAbs {
        index: u8,
        shift: u8,
        addr: u32,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
}

#[derive(Clone, Copy, Debug)]
pub enum CmpKind {
    Eq,
    Gt,
    Gtu,
    Ne,
    Lte,
    Lteu,
    /// Signed `>=` (used by the `jumprgtez` compare-to-zero jump).
    Gte,
}

/// Compare performed by a J4 compound compare-and-jump
/// (`J4_<cmp>_<cond>_jump[nv]_<hint>`).
#[derive(Clone, Copy, Debug)]
pub enum CmpJumpKind {
    /// `cmp.eq(Rs, Rt)` / for jumpnv `cmp.eq(Ns.new, Rt)`.
    Eq,
    /// `cmp.gt(Rs, Rt)` (signed).
    Gt,
    /// `cmp.gtu(Rs, Rt)` (unsigned).
    Gtu,
    /// `cmp.eq(Rs, #u5)` (the `_cmpeqi_` forms).
    EqImm(i32),
    /// `cmp.gt(Rs, #u5)` (signed, `_cmpgti_` forms).
    GtImm(i32),
    /// `cmp.gtu(Rs, #u5)` (unsigned, `_cmpgtui_` forms).
    GtuImm(u32),
    /// `cmp.eq(Rs, #-1)` (the `_cmpeqn1_` forms).
    EqN1,
    /// `cmp.gt(Rs, #-1)` (signed, `_cmpgtn1_` forms).
    GtN1,
    /// `cmp.lt(Rs, Rt)` == `cmp.gt(Rt, Rs)` (signed; only exists as jumpnv).
    Lt,
    /// `cmp.ltu(Rs, Rt)` == `cmp.gtu(Rt, Rs)` (unsigned; only exists as jumpnv).
    Ltu,
    /// `tstbit(Rs, #0)` — test bit 0 of Rs.
    TstBit0,
}

#[derive(Clone, Copy, Debug)]
pub enum ExtendKind {
    Sxt8,
    Sxt16,
    Zxt8,
    Zxt16,
}

#[derive(Clone, Copy, Debug)]
pub enum CombineOperand {
    Reg(u8),
    Imm(u32),
}

/// Source operand of a `J4_jumpset{i,r}` (`Rd = <#u6 | Rs> ; jump #r`).
#[derive(Clone, Copy, Debug)]
pub enum JumpSetSrc {
    Reg(u8),
    Imm(u32),
}

/// Read-modify-write memory operation (`memX(Rs+#u) OP= ...`).
#[derive(Clone, Copy, Debug)]
pub enum MemOpKind {
    Add,
    Sub,
    And,
    Or,
    /// `mem &= ~(1 << src)` — clear bit `src`.
    ClrBit,
    /// `mem |= (1 << src)` — set bit `src`.
    SetBit,
}

#[derive(Clone, Copy, Debug)]
pub enum MemOpSrc {
    Reg(u8),
    Imm(u32),
}

/// HVX §4.2, timing of the loaded vector relative to packet retirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VLoadMode {
    Normal,
    Current,
    Temporary,
}

#[derive(Clone, Copy, Debug)]
pub enum DecodedInsn {
    ImmExt {
        value: u32,
    },
    Add {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    Sub {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    And {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    AndImm {
        dst: u8,
        src: u8,
        imm: u32,
    },
    OrImm {
        dst: u8,
        src: u8,
        imm: u32,
    },
    Or {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    Xor {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    AddImm {
        dst: u8,
        src: u8,
        imm: i32,
    },
    SubImmRev {
        dst: u8,
        src: u8,
        imm: i32,
    },
    Mov {
        dst: u8,
        src: u8,
    },
    MovImm {
        dst: u8,
        imm: i32,
    },
    Abs {
        dst: u8,
        src: u8,
        sat: bool,
    },
    NegSat {
        dst: u8,
        src: u8,
    },
    Max {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    Maxu {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    Min {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    Minu {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    ClearCond {
        dst: u8,
        pred: PredCond,
    },
    Extend {
        dst: u8,
        src: u8,
        kind: ExtendKind,
    },
    Combine {
        dst: u8,
        high: CombineOperand,
        low: CombineOperand,
    },
    Load {
        dst: u8,
        addr: AddrMode,
        width: MemWidth,
        sign: MemSign,
        pred: Option<PredCond>,
    },
    /// Shift-and-insert FIFO load (`Ryy = memX_fifo(...)`, `L2_loadalign{b,h}` /
    /// `L4_loadalign{b,h}_{ap,ur}`). `dst_pair` is the EVEN register of the
    /// read-modify destination pair Ryy. The freshly loaded byte/halfword is
    /// shifted into the TOP of Ryy while the rest shifts right:
    /// `Ryy = (Ryy u>> w) | (zxt(load) << (64-w))`, where `w` is 8 (Byte) or
    /// 16 (Half). Reads Ryy at packet entry.
    LoadAlign {
        dst_pair: u8,
        addr: AddrMode,
        width: MemWidth,
        pred: Option<PredCond>,
    },
    /// Byte-unpack load (`Rd = memubh/membh(...)` / `Rdd = memubh/membh(...)`,
    /// `L2_loadbsw{2,4}` / `L2_loadbzw{2,4}` + `L4_*_{ap,ur}`). Loads `count`
    /// contiguous bytes (2 or 4) and unpacks each byte into a halfword lane,
    /// sign-extended (`bsw`, membh) or zero-extended (`bzw`, memubh). `count`==2
    /// writes the single 32-bit register `dst`; `count`==4 writes the register
    /// PAIR whose even half is `dst`.
    LoadUnpack {
        dst: u8,
        addr: AddrMode,
        count: u8,
        sign: MemSign,
        pred: Option<PredCond>,
    },
    Store {
        src: u8,
        addr: AddrMode,
        width: MemWidth,
        pred: Option<PredCond>,
        src_new: bool,
        /// `storerf` high-half store: the stored halfword is `Rt[31:16]`
        /// (always `MemWidth::Half`). `false` for all other stores.
        high_half: bool,
    },
    StoreImm {
        value: u32,
        addr: AddrMode,
        width: MemWidth,
        pred: Option<PredCond>,
    },
    AllocFrame {
        base: u8,
        size: u32,
    },
    DeallocFrame {
        base: u8,
        dst: Option<u8>,
        update_lr_fp: bool,
    },
    DeallocReturn {
        base: u8,
        dst: Option<u8>,
        pred: Option<PredCond>,
        update_lr_fp: bool,
    },
    Jump {
        offset: i32,
    },
    JumpCond {
        offset: i32,
        pred: u8,
        sense: bool,
        pred_new: bool,
    },
    JumpReg {
        src: u8,
    },
    JumpRegCond {
        src: u8,
        pred: u8,
        sense: bool,
        pred_new: bool,
    },
    /// `if (cmp.<kind>(Rs,#0)) jump #r13:2` — the J2 jumpr-compare-zero family
    /// (`jumprz`/`jumprnz`/`jumprgtez`/`jumprltez` and their `pt` hints). Despite
    /// the `jumpr` mnemonic these are DIRECT PC-relative jumps (target =
    /// `PC + offset`); only the *condition* is a register compare against zero.
    JumpRegZero {
        src: u8,
        kind: CmpKind,
        offset: i32,
    },
    /// `Rd = <value> ; jump #r` — the J4 jumpset{i,r} compound. Writes `Rd`
    /// (always, unconditionally) and then takes the PC-relative branch.
    JumpSet {
        dst: u8,
        value: JumpSetSrc,
        offset: i32,
    },
    /// Target prediction for a later indirect jump. Occupies JR slot 2.
    HintJumpReg {
        src: u8,
    },
    Nop,
    Call {
        offset: i32,
        /// `Some` for the predicated `J2_callt`/`J2_callf` forms: the call (and
        /// its `r31` link) only happens when the predicate condition holds.
        pred: Option<PredCond>,
    },
    CallReg {
        src: u8,
        /// `Some` for the predicated `J2_callrt`/`J2_callrf` forms.
        pred: Option<PredCond>,
    },
    Cmp {
        pred: u8,
        src1: u8,
        src2: u8,
        kind: CmpKind,
    },
    CmpImm {
        pred: u8,
        src: u8,
        imm: i32,
        kind: CmpKind,
        unsigned: bool,
    },
    Mul {
        dst: u8,
        src1: u8,
        src2: u8,
    },
    ShiftImm {
        dst: u8,
        src: u8,
        kind: ShiftKind,
        amount: u8,
    },
    ShiftReg {
        dst: u8,
        src: u8,
        amt: u8,
        kind: ShiftKind,
    },
    /// G4 guest-register access in slot 3, sharing the HVM event record.
    GuestTransfer(GuestTransfer),
    /// Solo ISDB handoff, or a no-op when the debugger is disabled.
    Breakpoint,
    Trace(crate::HexagonTraceInstruction),
    TfrCrR {
        dst: u8,
        src: u8,
    },
    TfrRrCr {
        dst: u8,
        src: u8,
    },
    /// `Rdd = Css`: read a control-register PAIR into a GPR pair (A4_tfrcpp).
    TfrCrRPair {
        dst: u8,
        src: u8,
    },
    /// `Cdd = Rss`: write a GPR pair into a control-register PAIR (A4_tfrpcp).
    TfrRrCrPair {
        dst: u8,
        src: u8,
    },
    /// `dczeroa(Rs)`: zero 32 bytes at a 32-byte aligned `Rs` (Y2_dczeroa).
    DcZero {
        base: u8,
    },
    LoopStartReg {
        loop_id: u8,
        start_offset: i32,
        count_reg: u8,
        /// `Some(n)` for the `spNloop0` (`J2_ploopNsr`) software-pipelined
        /// variants: also sets USR.LPCFG = n and presets P3 = 0. `None` for the
        /// plain `loop0`/`loop1`.
        lpcfg: Option<u8>,
    },
    LoopStartImm {
        loop_id: u8,
        start_offset: i32,
        count: u32,
        /// See `LoopStartReg::lpcfg`.
        lpcfg: Option<u8>,
    },
    Rte,
    Trap0 {
        imm: u8,
    },
    /// Solo system instruction. R0 is implicit in the historical form.
    Trap1 {
        reg: u8,
        imm: u8,
    },
    /// V69 temporary assignment. Rename this packet's V sources without
    /// writing the register file. A pair's second destination is dst xor 1.
    VTemp {
        dst: u8,
        low: u8,
        high: Option<u8>,
    },
    /// HVX vector load: `Vd = vmem(base + offset)`; `post_inc` updates `base` by
    /// that many bytes; `aligned` masks the effective address to a 128-byte
    /// boundary (false for the `vmemu` unaligned form).
    VLoad {
        dst: u8,
        base: u8,
        offset: i32,
        post_inc: Option<i32>,
        /// `ppu` post-increment by the modifier register Mu (`Some(modsel)`,
        /// 0 => M0/C6, 1 => M1/C7). Mutually exclusive with `post_inc` (the
        /// `pi` immediate form). The increment is the full Mu byte value.
        post_inc_mod: Option<u8>,
        aligned: bool,
        /// Normal loads only commit, current loads also forward, and
        /// temporary loads only forward to this packet.
        mode: VLoadMode,
        /// Scalar predicate for the `if (Pv[!]) Vd = vmem(...)` forms. On a false
        /// predicate the load is cancelled: no register write, no post-increment.
        pred: Option<PredCond>,
    },
    /// HVX vector store: `vmem(base + offset) = Vs`, optionally scalar-predicated
    /// (`if (Pv[!]) vmem(...) = Vs`).
    VStore {
        src: u8,
        base: u8,
        offset: i32,
        post_inc: Option<i32>,
        /// `ppu` post-increment by the modifier register Mu (`Some(modsel)`).
        post_inc_mod: Option<u8>,
        aligned: bool,
        pred: Option<PredCond>,
        /// Byte-mask store: `(Qv register, sense)`. When set, byte `i` is stored
        /// iff `Q.bit[i] == sense` (`qpred` => true, `nqpred` => false).
        qmask: Option<(u8, bool)>,
        /// When set, src is the raw Os field. Its upper bits count HVX
        /// issue positions and bit zero selects the producer's result.
        new_value: bool,
        /// `srls` (`vmem(...):scatter_release`): a scatter-release barrier with no
        /// vector source. Neither memory nor the base register is written.
        srls: bool,
    },
    /// HVX V65 scatter: for each element, store (or accumulate) the data element
    /// to `Rt + offset[i]` when the complete element lies within the
    /// region. Only scatter-accumulate aligns the offset. See `indexed.rs`.
    VScatter {
        /// Region base register `Rt`.
        base: u8,
        /// Modifier select for `Mu` (0 => M0/C6, 1 => M1/C7); holds `length-1`.
        modsel: u8,
        /// Offset vector register `Vv`, or the encoded first vector of the
        /// `Vvv` register pair for wide offsets.
        offsets: u8,
        /// Data vector register `Vw`.
        data: u8,
        /// Element size in bytes (2 = halfword, 4 = word).
        esz: u8,
        /// `true` for the half-word-offset (`hw`) double-resource forms: a 64
        /// word-sized offset pair feeding 64 halfword data elements.
        off_pair: bool,
        /// `true` for the accumulate (`_add`) forms (`*EA += data`).
        add: bool,
        /// Vector predicate `Qs` for the `q` (predicated) forms.
        pred: Option<u8>,
    },
    /// HVX V65 gather: read in-range (and, for `q` forms, predicate-on) elements
    /// from `Rt + offset[i]` into the per-packet gather scratch. A paired
    /// `vmem(Rs+#k)=vtmp.new` store commits only the gathered bytes (the rest of
    /// the destination is preserved). See `indexed.rs`.
    VGather {
        base: u8,
        modsel: u8,
        offsets: u8,
        esz: u8,
        off_pair: bool,
        pred: Option<u8>,
    },
    /// New-value store: stores the register produced earlier in this packet,
    /// selected by the `Nt8` field. The packet driver resolves `nt` to the
    /// producer register (using `Nt8 >> 1` as the back-distance among the
    /// packet's GPR producers) before execution.
    StoreNew {
        nt: u8,
        addr: AddrMode,
        width: MemWidth,
        pred: Option<PredCond>,
    },
    /// Load-locked (`Rd=memw_locked(Rs)` / `Rdd=memd_locked(Rs)`): a plain word /
    /// doubleword load at `Rs+0` that ALSO sets the LL reservation on that
    /// address. A later matching store-conditional succeeds; a store-conditional
    /// with no (or a stale) reservation fails.
    LoadLocked {
        dst: u8,
        base: u8,
        width: MemWidth,
    },
    /// Store-conditional / store-release at `Rs+0` (`memw_locked(Rs,Pd)=Rt`,
    /// `memd_locked(Rs,Pd)=Rtt`, and the `memX_rl(Rs):at/:st` release stores).
    /// `base` is Rs, `src` is the data register (the EVEN reg of the pair for
    /// `MemWidth::Double`). `success_pred` is `Some(Pd)` for the `_locked`
    /// store-conditional forms: the store happens and `Pd` is set TRUE (0xff)
    /// ONLY if the LL reservation set by a preceding load-locked matches `Rs`;
    /// otherwise the store is skipped and `Pd` is cleared. `None` for the plain
    /// release stores (always store; no reservation, no predicate side effect).
    StoreCond {
        src: u8,
        base: u8,
        width: MemWidth,
        success_pred: Option<u8>,
    },
    /// Vector byte splice (`Rdd=vspliceb(Rss,Rtt,#u3|Pu)`). The low `N` bytes
    /// come from `src_low` (Rss) and the high `8-N` bytes from `src_high` (Rtt);
    /// `amount` gives `N` (an immediate `#u3` or `Pu & 7`). A register-pair write
    /// to `dst` (the even reg of Rdd); touches no memory.
    Vsplice {
        dst: u8,
        src_low: u8,
        src_high: u8,
        amount: SpliceAmount,
    },
    MemOp {
        base: u8,
        offset: i32,
        width: MemWidth,
        op: MemOpKind,
        src: MemOpSrc,
    },
    /// J4 compound compare-and-jump (`J4_<cmp>_<cond>_jump[nv]_<hint>`): a single
    /// instruction that evaluates a compare. Predicate-writing forms branch
    /// on the aggregate P0/P1.new value; new-value register forms branch on
    /// their own comparison result.
    ///
    /// * `kind` is the comparison (reg/reg, reg/imm, or vs the constants -1 / bit
    ///   0). `src1` is `Rs` (or, when `new_value` is set, the `Ns8` producer
    ///   index resolved against the packet's GPR producers exactly like a
    ///   new-value store). `src2` is `Rt` for the register/`Lt`/`Ltu` forms.
    /// * `write_pred` is `Some(p)` for the predicate-writing `_jump` forms
    ///   (`tp0`/`fp0` write P0, `tp1`/`fp1` write P1); it is `None` for the
    ///   `_jumpnv` (new-value compare-and-branch) forms which write no predicate.
    /// * `sense` is `true` for the `t*` (jump-if-true) forms and `false` for the
    ///   `f*` (jump-if-false) forms.
    /// * `offset` is the (already `<<2`-scaled) PC-relative branch displacement.
    CompoundCmpJump {
        kind: CmpJumpKind,
        src1: u8,
        src2: u8,
        write_pred: Option<u8>,
        sense: bool,
        new_value: bool,
        offset: i32,
    },
    /// A recognized scalar or HVX instruction dispatched by opcode.
    /// The word and field descriptors belong to this exact encoding.
    Generated(DecodedOp),
    /// Unallocated, unavailable or rejected by operand validation.
    Unknown(u32),
    /// TypeCR supervisor-register move or SGP exchange in slot 3.
    SupervisorTransfer(SupervisorTransfer),
    System(SystemOperation<u8>),
}

pub struct DecodedWord {
    pub insn: DecodedInsn,
    pub used_ext: bool,
    pub opcode: Option<Opcode>,
}

pub struct DecodedSub {
    pub insn: DecodedInsn,
    pub opcode: Option<Opcode>,
}
