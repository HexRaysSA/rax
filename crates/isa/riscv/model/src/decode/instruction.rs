/// A decoded RISC-V operation. One variant per architectural operation across
/// the I/M/A/F/D/C and Zb* extensions; operand fields live in [`Insn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum Op {
    // ---- RV32I / RV64I base ----
    Lui,
    Auipc,
    Jal,
    Jalr,
    Beq,
    Bne,
    Blt,
    Bge,
    Bltu,
    Bgeu,
    Lb,
    Lh,
    Lw,
    Lbu,
    Lhu,
    Lwu,
    Ld,
    LdPair,
    Sb,
    Sh,
    Sw,
    Sd,
    SdPair,
    Addi,
    Slti,
    Sltiu,
    Xori,
    Ori,
    Andi,
    Slli,
    Srli,
    Srai,
    Add,
    Sub,
    Sll,
    Slt,
    Sltu,
    Xor,
    Srl,
    Sra,
    Or,
    And,
    Addiw,
    Slliw,
    Srliw,
    Sraiw,
    Addw,
    Subw,
    Sllw,
    Sltw,
    Srlw,
    Sraw,
    Fence,
    FenceI,
    Pause,
    NtlP1,
    NtlPall,
    NtlS1,
    NtlAll,
    CboInval,
    CboClean,
    CboFlush,
    CboZero,
    PrefetchI,
    PrefetchR,
    PrefetchW,
    Ecall,
    Ebreak,
    // ---- Zcmp / Zcmt compressed-only ops ----
    CmPush,
    CmPop,
    CmPopRetz,
    CmPopRet,
    CmMvsa01,
    CmMva01s,
    CmJt,
    CmJalt,
    // ---- privileged / system (subset) ----
    Mret,
    Sret,
    Wfi,
    WrsNto,
    WrsSto,
    /// Legacy user trap-return encoding; reserved by the current privileged ISA.
    Uret,
    /// Legacy supervisor fence encoding; reserved by the current privileged ISA.
    SfenceVm,
    SfenceVma,
    SinvalVma,
    SfenceWInval,
    SfenceInvalIr,
    HfenceVvma,
    HfenceGvma,
    HinvalVvma,
    HinvalGvma,
    HlvB,
    HlvH,
    HlvW,
    HlvD,
    HlvBu,
    HlvHu,
    HlvWu,
    HlvxHu,
    HlvxWu,
    HsvB,
    HsvH,
    HsvW,
    HsvD,
    // ---- Zicsr ----
    Csrrw,
    Csrrs,
    Csrrc,
    Csrrwi,
    Csrrsi,
    Csrrci,
    // ---- M ----
    Mul,
    Mulh,
    Mulhsu,
    Mulhu,
    Div,
    Divu,
    Rem,
    Remu,
    Mulw,
    Divw,
    Divuw,
    Remw,
    Remuw,
    // ---- A (word) ----
    LrW,
    ScW,
    AmoswapW,
    AmoaddW,
    AmoxorW,
    AmoandW,
    AmoorW,
    AmominW,
    AmomaxW,
    AmominuW,
    AmomaxuW,
    AmocasW,
    // ---- A (double) ----
    LrD,
    ScD,
    AmoswapD,
    AmoaddD,
    AmoxorD,
    AmoandD,
    AmoorD,
    AmominD,
    AmomaxD,
    AmominuD,
    AmomaxuD,
    AmocasD,
    // ---- Zacas (quadword; RV64 register-pair form) ----
    AmocasQ,
    // ---- F (single precision) ----
    Flw,
    Fsw,
    FmaddS,
    FmsubS,
    FnmsubS,
    FnmaddS,
    FaddS,
    FsubS,
    FmulS,
    FdivS,
    FsqrtS,
    FsgnjS,
    FsgnjnS,
    FsgnjxS,
    FminS,
    FmaxS,
    FcvtWS,
    FcvtWuS,
    FcvtLS,
    FcvtLuS,
    FmvXW,
    FeqS,
    FltS,
    FleS,
    FclassS,
    FcvtSW,
    FcvtSWu,
    FcvtSL,
    FcvtSLu,
    FmvWX,
    // ---- D (double precision) ----
    Fld,
    Fsd,
    FmaddD,
    FmsubD,
    FnmsubD,
    FnmaddD,
    FaddD,
    FsubD,
    FmulD,
    FdivD,
    FsqrtD,
    FsgnjD,
    FsgnjnD,
    FsgnjxD,
    FminD,
    FmaxD,
    FcvtSD,
    FcvtDS,
    FeqD,
    FltD,
    FleD,
    FclassD,
    FcvtWD,
    FcvtWuD,
    FcvtLD,
    FcvtLuD,
    FcvtDW,
    FcvtDWu,
    FcvtDL,
    FcvtDLu,
    FmvXD,
    FmvDX,
    /// Zfa RV32-only move of the high 32 bits of an f64 register to an x register.
    FmvhXD,
    /// Zfa RV32-only pack of two x registers into an f64 register.
    FmvpDX,
    // ---- Q (quad precision; decode/disassembly parity) ----
    Flq,
    Fsq,
    FmaddQ,
    FmsubQ,
    FnmsubQ,
    FnmaddQ,
    FaddQ,
    FsubQ,
    FmulQ,
    FdivQ,
    FsqrtQ,
    FsgnjQ,
    FsgnjnQ,
    FsgnjxQ,
    FminQ,
    FmaxQ,
    FcvtSQ,
    FcvtQS,
    FcvtDQ,
    FcvtQD,
    FcvtHQ,
    FcvtQH,
    FeqQ,
    FltQ,
    FleQ,
    FclassQ,
    FcvtWQ,
    FcvtWuQ,
    FcvtLQ,
    FcvtLuQ,
    FcvtQW,
    FcvtQWu,
    FcvtQL,
    FcvtQLu,
    // ---- Zba ----
    Sh1add,
    Sh2add,
    Sh3add,
    AddUw,
    Sh1addUw,
    Sh2addUw,
    Sh3addUw,
    SlliUw,
    // ---- Zbb ----
    Andn,
    Orn,
    Xnor,
    Clz,
    Ctz,
    Cpop,
    Max,
    Maxu,
    Min,
    Minu,
    SextB,
    SextH,
    ZextH,
    Rol,
    Ror,
    Rori,
    Orcb,
    Rev8,
    Clzw,
    Ctzw,
    Cpopw,
    Rolw,
    Rorw,
    Roriw,
    // ---- Zbc ----
    Clmul,
    Clmulh,
    Clmulr,
    // ---- Zbs ----
    Bclr,
    Bclri,
    Bext,
    Bexti,
    Binv,
    Binvi,
    Bset,
    Bseti,
    // ---- Zicond ----
    CzeroEqz,
    CzeroNez,
    // ---- Zfa ----
    FliS,
    FliD,
    FminmS,
    FmaxmS,
    FminmD,
    FmaxmD,
    FroundS,
    FroundnxS,
    FroundD,
    FroundnxD,
    FleqS,
    FltqS,
    FleqD,
    FltqD,
    FcvtmodWD,
    // ---- Zbkb ----
    Pack,
    Packh,
    Packw,
    Brev8,
    Zip,
    Unzip,
    // ---- Zfh (half precision) ----
    Flh,
    Fsh,
    FaddH,
    FsubH,
    FmulH,
    FdivH,
    FsqrtH,
    FmaddH,
    FmsubH,
    FnmsubH,
    FnmaddH,
    FsgnjH,
    FsgnjnH,
    FsgnjxH,
    FminH,
    FmaxH,
    FeqH,
    FltH,
    FleH,
    FclassH,
    FcvtSH,
    FcvtHS,
    FcvtDH,
    FcvtHD,
    FcvtWH,
    FcvtWuH,
    FcvtLH,
    FcvtLuH,
    FcvtHW,
    FcvtHWu,
    FcvtHL,
    FcvtHLu,
    FmvXH,
    FmvHX,
    // ---- Zfh + Zfa (half) ----
    FliH,
    FminmH,
    FmaxmH,
    FroundH,
    FroundnxH,
    FleqH,
    FltqH,
    // ---- Zbkx ----
    Xperm4,
    Xperm8,
    // ---- Zknh (SHA) ----
    Sha256Sig0,
    Sha256Sig1,
    Sha256Sum0,
    Sha256Sum1,
    Sha512Sig0,
    Sha512Sig1,
    Sha512Sum0,
    Sha512Sum1,
    Sha512Sig0l,
    Sha512Sig0h,
    Sha512Sig1l,
    Sha512Sig1h,
    Sha512Sum0r,
    Sha512Sum1r,
    // ---- Zksh (SM3) ----
    Sm3p0,
    Sm3p1,
    // ---- Zksed (SM4) ----
    Sm4ed,
    Sm4ks,
    // ---- Zkne / Zknd (AES) ----
    Aes32esi,
    Aes32esmi,
    Aes32dsi,
    Aes32dsmi,
    Aes64es,
    Aes64esm,
    Aes64ds,
    Aes64dsm,
    Aes64ks1i,
    Aes64ks2,
    Aes64im,
    // ---- V (vector configuration) ----
    Vsetvli,
    Vsetivli,
    Vsetvl,
    // ---- V (vector load/store, unit-stride; width in funct3) ----
    Vle,
    Vse,
    Vlse,
    Vsse,
    Vlxei,
    Vsxei,
    Vlm,
    Vsm,
    Vlre,
    Vsre,
    Vlseg,
    Vsseg,
    Vleff,
    // ---- V (vector integer arithmetic; form vv/vx/vi in funct3) ----
    Vadd,
    Vsub,
    Vrsub,
    Vand,
    Vor,
    Vxor,
    Vminu,
    Vmin,
    Vmaxu,
    Vmax,
    Vsll,
    Vsrl,
    Vsra,
    Vmerge, // also vmv.v.* when vm=1
    Vmseq,
    Vmsne,
    Vmsltu,
    Vmslt,
    Vmsleu,
    Vmsle,
    Vmsgtu,
    Vmsgt,
    // ---- V (OPMVV/OPMVX integer multiply/divide) ----
    Vmul,
    Vmulh,
    Vmulhu,
    Vmulhsu,
    Vdivu,
    Vdiv,
    Vremu,
    Vrem,
    Vmacc,
    Vnmsac,
    Vmadd,
    Vnmsub,
    // ---- V (OPFVV/OPFVF floating point) ----
    Vfadd,
    Vfsub,
    Vfrsub,
    Vfmul,
    Vfdiv,
    Vfrdiv,
    Vfsqrt,
    Vfmin,
    Vfmax,
    Vfsgnj,
    Vfsgnjn,
    Vfsgnjx,
    Vmfeq,
    Vmfne,
    Vmflt,
    Vmfle,
    Vmfgt,
    Vmfge,
    Vfmacc,
    Vfnmacc,
    Vfmsac,
    Vfnmsac,
    Vfmadd,
    Vfnmadd,
    Vfmsub,
    Vfnmsub,
    Vfmerge, // also vfmv.v.f when vm=1
    // ---- V (OPMVV integer reductions) ----
    Vredsum,
    Vredand,
    Vredor,
    Vredxor,
    Vredminu,
    Vredmin,
    Vredmaxu,
    Vredmax,
    // ---- V (OPFVV floating-point reductions) ----
    Vfredusum,
    Vfredosum,
    Vfredmin,
    Vfredmax,
    // ---- V (scalar element moves: lane 0 <-> x/f register) ----
    VmvXS,
    VmvSX,
    VfmvFS,
    VfmvSF,
    // ---- V (mask-register logical) ----
    Vmand,
    Vmnand,
    Vmandn,
    Vmxor,
    Vmor,
    Vmnor,
    Vmorn,
    Vmxnor,
    // ---- V (integer zero/sign extension, VXUNARY0) ----
    VzextVf2,
    VsextVf2,
    VzextVf4,
    VsextVf4,
    VzextVf8,
    VsextVf8,
    // ---- V (mask population / set / index) ----
    Vcpop,
    Vfirst,
    Vmsbf,
    Vmsof,
    Vmsif,
    Viota,
    Vid,
    // ---- V (slides) ----
    Vslideup,
    Vslidedown,
    Vslide1up,
    Vslide1down,
    Vfslide1up,
    Vfslide1down,
    Vrgather,
    Vrgatherei16,
    Vcompress,
    // ---- V (add/subtract with carry/borrow) ----
    Vadc,
    Vmadc,
    Vsbc,
    Vmsbc,
    // ---- V (saturating fixed-point add/subtract) ----
    Vsaddu,
    Vsadd,
    Vssubu,
    Vssub,
    // ---- V (averaging add/subtract) ----
    Vaaddu,
    Vaadd,
    Vasubu,
    Vasub,
    // ---- V (scaling shift / fractional multiply) ----
    Vssrl,
    Vssra,
    Vsmul,
    // ---- V (widening integer add/subtract) ----
    Vwaddu,
    Vwadd,
    Vwsubu,
    Vwsub,
    VwadduW,
    VwaddW,
    VwsubuW,
    VwsubW,
    // ---- V (widening integer multiply / multiply-accumulate) ----
    Vwmulu,
    Vwmulsu,
    Vwmul,
    Vwmaccu,
    Vwmacc,
    Vwmaccsu,
    Vwmaccus,
    // ---- V (narrowing shift / clip) ----
    Vnsrl,
    Vnsra,
    Vnclipu,
    Vnclip,
    // ---- V (single-width FP/integer conversions, VFUNARY0) ----
    VfcvtXuF,
    VfcvtXF,
    VfcvtFXu,
    VfcvtFX,
    VfcvtRtzXuF,
    VfcvtRtzXF,
    // ---- V (widening FP/integer conversions) ----
    VfwcvtXuF,
    VfwcvtXF,
    VfwcvtFXu,
    VfwcvtFX,
    VfwcvtFF,
    VfwcvtRtzXuF,
    VfwcvtRtzXF,
    // ---- V (narrowing FP/integer conversions) ----
    VfncvtXuF,
    VfncvtXF,
    VfncvtFXu,
    VfncvtFX,
    VfncvtFF,
    VfncvtRodFF,
    VfncvtRtzXuF,
    VfncvtRtzXF,
    // ---- V (widening FP arithmetic) ----
    Vfwadd,
    Vfwsub,
    Vfwmul,
    VfwaddW,
    VfwsubW,
    Vfwmacc,
    Vfwnmacc,
    Vfwmsac,
    Vfwnmsac,
    // ---- V (widening reductions) ----
    Vwredsumu,
    Vwredsum,
    Vfwredusum,
    Vfwredosum,
    // ---- V (classify / whole-register move) ----
    Vfclass,
    Vmvr,
    // ---- V (reciprocal / rsqrt estimates) ----
    Vfrsqrt7,
    Vfrec7,
    // ---- Xsoteria (Google Soteria/GSC vendor extension, RV32) ----
    /// Generalized bit-reverse, register control (CUSTOM-1).
    Grev,
    /// Generalized bit-reverse, immediate control (CUSTOM-0).
    Grevi,
    /// Clear bit `rs2`, register form (CUSTOM-1).
    Bitc,
    /// Clear bit `imm5`, immediate form (CUSTOM-0).
    Bitci,
    /// Set bit `rs2`, register form (CUSTOM-1).
    Bits,
    /// Set bit `imm5`, immediate form (CUSTOM-0).
    Bitsi,
    /// Find last (most-significant) set bit (CUSTOM-0).
    Fls,
    /// Population count (CUSTOM-0).
    Pcnt,
    // ---- Andes XAndesPerf vendor extension ----
    NdsLbgp,
    NdsLbugp,
    NdsLhgp,
    NdsLhugp,
    NdsLwgp,
    NdsLwugp,
    NdsLdgp,
    NdsSbgp,
    NdsShgp,
    NdsSwgp,
    NdsSdgp,
    NdsAddigp,
    NdsBfoz,
    NdsBfos,
    NdsBbc,
    NdsBbs,
    NdsBeqc,
    NdsBnec,
    NdsLeaH,
    NdsLeaW,
    NdsLeaD,
    NdsLeaBZe,
    NdsLeaHZe,
    NdsLeaWZe,
    NdsLeaDZe,
    NdsFfb,
    NdsFfmism,
    NdsFfzmism,
    NdsFlmism,
    // ---- T-Head/Xuantie XThead vendor extension ----
    ThDcacheCall,
    ThDcacheCiall,
    ThDcacheIall,
    ThDcacheCpa,
    ThDcacheCipa,
    ThDcacheIpa,
    ThDcacheCva,
    ThDcacheCiva,
    ThDcacheIva,
    ThDcacheCsw,
    ThDcacheCisw,
    ThDcacheIsw,
    ThDcacheCpal1,
    ThDcacheCval1,
    ThIcacheIall,
    ThIcacheIalls,
    ThIcacheIpa,
    ThIcacheIva,
    ThL2cacheCall,
    ThL2cacheCiall,
    ThL2cacheIall,
    ThSfenceVmas,
    ThSync,
    ThSyncS,
    ThSyncI,
    ThSyncIS,
    ThIpush,
    ThIpop,
    ThAddsl,
    ThSrri,
    ThSrriw,
    ThExt,
    ThExtu,
    ThFf0,
    ThFf1,
    ThRev,
    ThRevw,
    ThTstNbz,
    ThTst,
    ThMveqz,
    ThMvnez,
    ThMula,
    ThMulah,
    ThMulaw,
    ThMuls,
    ThMulsh,
    ThMulsw,
    ThFmvHwX,
    ThFmvXHw,
    ThAndn,
    ThOrn,
    ThXorn,
    ThPackl,
    ThPackh,
    ThPackhl,
    ThLbia,
    ThLbib,
    ThLbuia,
    ThLbuib,
    ThLhia,
    ThLhib,
    ThLhuia,
    ThLhuib,
    ThLwia,
    ThLwib,
    ThLwuia,
    ThLwuib,
    ThLdia,
    ThLdib,
    ThSbia,
    ThSbib,
    ThShia,
    ThShib,
    ThSwia,
    ThSwib,
    ThSdia,
    ThSdib,
    ThLrb,
    ThLrbu,
    ThLrh,
    ThLrhu,
    ThLrw,
    ThLrwu,
    ThLrd,
    ThSrb,
    ThSrh,
    ThSrw,
    ThSrd,
    ThLurb,
    ThLurbu,
    ThLurh,
    ThLurhu,
    ThLurw,
    ThLurwu,
    ThLurd,
    ThSurb,
    ThSurh,
    ThSurw,
    ThSurd,
    ThLdd,
    ThLwd,
    ThLwud,
    ThSdd,
    ThSwd,
    ThFlrd,
    ThFlrw,
    ThFlurd,
    ThFlurw,
    ThFsrd,
    ThFsrw,
    ThFsurd,
    ThFsurw,
    ThVmaqa,
    ThVmaqau,
    ThVmaqasu,
    ThVmaqaus,
    ThVpmaqa,
    ThVpmaqau,
    ThVpmaqasu,
    ThVpmaqaus,
    ThVpnclip,
    ThVpnclipu,
    ThVpwadd,
    ThVpwaddu,
    // ---- Hazard3 (Xh3power/Xh3bextm vendor extension) ----
    /// Enter sleep until unblock or interrupt hint (`slt x0, x0, x0`).
    H3Block,
    /// Post unblock signal hint (`slt x0, x0, x1`).
    H3Unblock,
    /// Bit extract multiple, register shift amount (CUSTOM-0).
    H3Bextm,
    /// Bit extract multiple, immediate shift amount (CUSTOM-0).
    H3Bextmi,
    // ---- sentinel ----
    Illegal,
}

impl Op {
    /// `true` if this is a floating-point (F/D) operation handled by the FP
    /// execution path.
    pub fn is_fp(self) -> bool {
        use Op::*;
        matches!(
            self,
            Flw | Fsw
                | FmaddS
                | FmsubS
                | FnmsubS
                | FnmaddS
                | FaddS
                | FsubS
                | FmulS
                | FdivS
                | FsqrtS
                | FsgnjS
                | FsgnjnS
                | FsgnjxS
                | FminS
                | FmaxS
                | FcvtWS
                | FcvtWuS
                | FcvtLS
                | FcvtLuS
                | FmvXW
                | FeqS
                | FltS
                | FleS
                | FclassS
                | FcvtSW
                | FcvtSWu
                | FcvtSL
                | FcvtSLu
                | FmvWX
                | Fld
                | Fsd
                | FmaddD
                | FmsubD
                | FnmsubD
                | FnmaddD
                | FaddD
                | FsubD
                | FmulD
                | FdivD
                | FsqrtD
                | FsgnjD
                | FsgnjnD
                | FsgnjxD
                | FminD
                | FmaxD
                | FcvtSD
                | FcvtDS
                | FeqD
                | FltD
                | FleD
                | FclassD
                | FcvtWD
                | FcvtWuD
                | FcvtLD
                | FcvtLuD
                | FcvtDW
                | FcvtDWu
                | FcvtDL
                | FcvtDLu
                | FmvXD
                | FmvDX
                | FmvhXD
                | FmvpDX
                | Flq
                | Fsq
                | FmaddQ
                | FmsubQ
                | FnmsubQ
                | FnmaddQ
                | FaddQ
                | FsubQ
                | FmulQ
                | FdivQ
                | FsqrtQ
                | FsgnjQ
                | FsgnjnQ
                | FsgnjxQ
                | FminQ
                | FmaxQ
                | FcvtSQ
                | FcvtQS
                | FcvtDQ
                | FcvtQD
                | FcvtHQ
                | FcvtQH
                | FeqQ
                | FltQ
                | FleQ
                | FclassQ
                | FcvtWQ
                | FcvtWuQ
                | FcvtLQ
                | FcvtLuQ
                | FcvtQW
                | FcvtQWu
                | FcvtQL
                | FcvtQLu
                | FliS
                | FliD
                | FminmS
                | FmaxmS
                | FminmD
                | FmaxmD
                | FroundS
                | FroundnxS
                | FroundD
                | FroundnxD
                | FleqS
                | FltqS
                | FleqD
                | FltqD
                | FcvtmodWD
                | Flh
                | Fsh
                | FaddH
                | FsubH
                | FmulH
                | FdivH
                | FsqrtH
                | FmaddH
                | FmsubH
                | FnmsubH
                | FnmaddH
                | FsgnjH
                | FsgnjnH
                | FsgnjxH
                | FminH
                | FmaxH
                | FeqH
                | FltH
                | FleH
                | FclassH
                | FcvtSH
                | FcvtHS
                | FcvtDH
                | FcvtHD
                | FcvtWH
                | FcvtWuH
                | FcvtLH
                | FcvtLuH
                | FcvtHW
                | FcvtHWu
                | FcvtHL
                | FcvtHLu
                | FmvXH
                | FmvHX
                | FliH
                | FminmH
                | FmaxmH
                | FroundH
                | FroundnxH
                | FleqH
                | FltqH
        )
    }
}

/// A fully decoded instruction with all operand fields resolved.
#[derive(Clone, Copy, Debug)]
pub struct Insn {
    /// The operation.
    pub op: Op,
    /// Destination register (or `rd` for FP).
    pub rd: u8,
    /// First source register.
    pub rs1: u8,
    /// Second source register.
    pub rs2: u8,
    /// Third source register (FMA only).
    pub rs3: u8,
    /// Sign-extended immediate (semantics depend on `op`).
    pub imm: i64,
    /// `funct3` field, reused as the FP rounding-mode field.
    pub funct3: u8,
    /// CSR address (Zicsr) — also carries the 5-bit zimm in `rs1` for the
    /// immediate CSR forms.
    pub csr: u16,
    /// Atomic ordering bit `aq`.
    pub aq: bool,
    /// Atomic ordering bit `rl`.
    pub rl: bool,
    /// Encoded length in bytes (2 for compressed, 4 otherwise).
    pub len: u8,
    /// The raw little-endian instruction bits.
    pub raw: u32,
}

impl Insn {
    /// An illegal instruction of the given length carrying its raw bits.
    pub(super) fn illegal(raw: u32, len: u8) -> Self {
        Insn {
            op: Op::Illegal,
            rd: 0,
            rs1: 0,
            rs2: 0,
            rs3: 0,
            imm: 0,
            funct3: 0,
            csr: 0,
            aq: false,
            rl: false,
            len,
            raw,
        }
    }

    /// An illegal 16-bit (compressed) parcel.
    pub(crate) fn illegal_compressed(half: u16) -> Self {
        Insn::illegal(half as u32, 2)
    }

    /// `true` for [`Op::Illegal`].
    #[inline]
    pub fn is_illegal(&self) -> bool {
        matches!(self.op, Op::Illegal)
    }

    /// The rounding-mode field of a floating-point instruction.
    #[inline]
    pub fn rm(&self) -> u8 {
        self.funct3
    }
}
