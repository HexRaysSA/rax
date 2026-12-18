//! HVX packet input renaming, vector memory, scatter and gather decoding.
use super::*;

const HVX_VEC_BYTES: i32 = 128;

/// HVX vmem addressing mode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum VAddr {
    /// `vmem(Rt+#s4)` — offset form (base field `t`, immediate is the offset).
    Ai,
    /// `vmem(Rt++#s3)` — post-increment by an immediate (base field `x`).
    Pi,
    /// `vmem(Rt++Mu)` — post-increment by the modifier register (base field `x`,
    /// modifier-select field `u`: 0 => M0/C6, 1 => M1/C7).
    Ppu,
}

impl VAddr {
    /// Base register field letter: `t` for the offset form, `x` (read-modify) for
    /// either post-increment form.
    fn base_letter(self) -> u8 {
        match self {
            VAddr::Ai => b't',
            VAddr::Pi | VAddr::Ppu => b'x',
        }
    }

    /// Resolve to `(offset, post_inc, post_inc_mod)` from the decoded fields.
    fn addr_fields(self, decoded: &DecodedOp) -> Option<(i32, Option<i32>, Option<u8>)> {
        match self {
            VAddr::Ai => {
                let imm = decode_field_simm(decoded, b'i', None)?.0 * HVX_VEC_BYTES;
                Some((imm, None, None))
            }
            VAddr::Pi => {
                let imm = decode_field_simm(decoded, b'i', None)?.0 * HVX_VEC_BYTES;
                Some((0, Some(imm), None))
            }
            VAddr::Ppu => {
                let modsel = field_u8(decoded, b'u')?;
                Some((0, None, Some(modsel)))
            }
        }
    }
}

/// Decode an HVX vector load `Vd = vmem(...)`. `am` selects the addressing mode.
fn vmem_load(decoded: &DecodedOp, am: VAddr, aligned: bool) -> Option<(DecodedInsn, bool)> {
    vmem_load_full(decoded, am, aligned, VLoadMode::Normal, None)
}

/// Scalar-predicated VMEM loads use the packet-entry Pv bit zero.
fn vmem_load_pred(
    decoded: &DecodedOp,
    am: VAddr,
    aligned: bool,
    sense: bool,
    mode: VLoadMode,
) -> Option<(DecodedInsn, bool)> {
    let pred = pred_cond(field_u8(decoded, b'v')?, sense, false);
    vmem_load_full(decoded, am, aligned, mode, Some(pred))
}

fn vmem_load_full(
    decoded: &DecodedOp,
    am: VAddr,
    aligned: bool,
    mode: VLoadMode,
    pred: Option<PredCond>,
) -> Option<(DecodedInsn, bool)> {
    let dst = field_u8(decoded, b'd')?;
    let base = field_u8(decoded, am.base_letter())?;
    let (offset, post_inc, post_inc_mod) = am.addr_fields(decoded)?;
    Some((
        DecodedInsn::VLoad {
            dst,
            base,
            offset,
            post_inc,
            post_inc_mod,
            aligned,
            mode,
            pred,
        },
        false,
    ))
}

fn vmem_store(decoded: &DecodedOp, am: VAddr, aligned: bool) -> Option<(DecodedInsn, bool)> {
    vmem_store_pred(decoded, am, aligned, None)
}

/// `pred_sense`: `Some(true)` for `if (Pv) ...`, `Some(false)` for `if (!Pv) ...`,
/// `None` for an unconditional store. The predicate operand is field `v`.
fn vmem_store_pred(
    decoded: &DecodedOp,
    am: VAddr,
    aligned: bool,
    pred_sense: Option<bool>,
) -> Option<(DecodedInsn, bool)> {
    let src = field_u8(decoded, b's')?;
    let base = field_u8(decoded, am.base_letter())?;
    let (offset, post_inc, post_inc_mod) = am.addr_fields(decoded)?;
    let pred = match pred_sense {
        Some(sense) => Some(pred_cond(field_u8(decoded, b'v')?, sense, false)),
        None => None,
    };
    Some((
        DecodedInsn::VStore {
            src,
            base,
            offset,
            post_inc,
            post_inc_mod,
            aligned,
            pred,
            qmask: None,
            new_value: false,
            srls: false,
        },
        false,
    ))
}

/// Byte-masked vector store `if (Qv[!]) vmem(...) = Vs` (`qpred`/`nqpred`).
fn vmem_store_q(decoded: &DecodedOp, am: VAddr, sense: bool) -> Option<(DecodedInsn, bool)> {
    let src = field_u8(decoded, b's')?;
    let base = field_u8(decoded, am.base_letter())?;
    let qv = field_u8(decoded, b'v')?;
    let (offset, post_inc, post_inc_mod) = am.addr_fields(decoded)?;
    Some((
        DecodedInsn::VStore {
            src,
            base,
            offset,
            post_inc,
            post_inc_mod,
            aligned: true,
            pred: None,
            qmask: Some((qv, sense)),
            new_value: false,
            srls: false,
        },
        false,
    ))
}

/// New-value vector store `vmem(...) = V.new` (`vS32b_new[_pred|_npred]`). The
/// `.new` source is the vector produced earlier in this packet (or the per-packet
/// gather scratch for the `vmem=vtmp.new` idiom); the executor resolves it. Base
/// register field is `t` (offset) or `x` (post-inc). `pred_sense` is `Some` for
/// the scalar-predicated `if (Pv[!])` forms (predicate field `v`).
fn vmem_store_new(
    decoded: &DecodedOp,
    am: VAddr,
    pred_sense: Option<bool>,
) -> Option<(DecodedInsn, bool)> {
    let base = field_u8(decoded, am.base_letter())?;
    let (offset, post_inc, post_inc_mod) = am.addr_fields(decoded)?;
    let pred = match pred_sense {
        Some(sense) => Some(pred_cond(field_u8(decoded, b'v')?, sense, false)),
        None => None,
    };
    Some((
        DecodedInsn::VStore {
            src: field_u8(decoded, b's')?,
            base,
            offset,
            post_inc,
            post_inc_mod,
            aligned: true,
            pred,
            qmask: None,
            new_value: true,
            srls: false,
        },
        false,
    ))
}

/// Store-release barrier `vmem(...):scatter_release` (`vS32b_srls`). No vector
/// source, memory write or base-register update.
fn vmem_store_srls(decoded: &DecodedOp, am: VAddr) -> Option<(DecodedInsn, bool)> {
    let base = field_u8(decoded, am.base_letter())?;
    let (offset, post_inc, post_inc_mod) = am.addr_fields(decoded)?;
    Some((
        DecodedInsn::VStore {
            src: 0,
            base,
            offset,
            post_inc,
            post_inc_mod,
            aligned: true,
            pred: None,
            qmask: None,
            new_value: false,
            srls: true,
        },
        false,
    ))
}

/// HVX V65 scatter (`vscatter(Rt,Mu,Vv.{w,h})[.{w,h}][+]=Vw`). `esz` is the data
/// element size (2 or 4); `off_pair` selects the `Vvv.w` double-resource forms;
/// `add` selects accumulate; `pred_sense` (`Some`) marks the `q` predicated forms.
fn vscatter(
    decoded: &DecodedOp,
    esz: u8,
    off_pair: bool,
    add: bool,
    predicated: bool,
) -> Option<(DecodedInsn, bool)> {
    let base = field_u8(decoded, b't')?;
    let modsel = field_u8(decoded, b'u')?;
    let offsets = field_u8(decoded, b'v')?;
    let data = field_u8(decoded, b'w')?;
    let pred = if predicated {
        Some(field_u8(decoded, b's')?)
    } else {
        None
    };
    Some((
        DecodedInsn::VScatter {
            base,
            modsel,
            offsets,
            data,
            esz,
            off_pair,
            add,
            pred,
        },
        false,
    ))
}

/// HVX V65 gather (`vtmp.{w,h}=vgather(Rt,Mu,Vv.{w,h}).{w,h}`). The gather has no
/// architectural destination; it writes the per-packet scratch consumed by a
/// paired `vmem(Rs+#k)=vtmp.new`.
fn vgather(
    decoded: &DecodedOp,
    esz: u8,
    off_pair: bool,
    predicated: bool,
) -> Option<(DecodedInsn, bool)> {
    let base = field_u8(decoded, b't')?;
    let modsel = field_u8(decoded, b'u')?;
    let offsets = field_u8(decoded, b'v')?;
    let pred = if predicated {
        Some(field_u8(decoded, b's')?)
    } else {
        None
    };
    Some((
        DecodedInsn::VGather {
            base,
            modsel,
            offsets,
            esz,
            off_pair,
            pred,
        },
        false,
    ))
}

pub(super) fn decode_hvx(decoded: &DecodedOp) -> Option<(DecodedInsn, bool)> {
    match decoded.opcode {
        // V69 HVX p. 69. Vdd.v[0] takes Vv and Vdd.v[1] takes Vu.
        Opcode::V6_vassign_tmp | Opcode::V6_vcombine_tmp => {
            let dst = field_u8(decoded, b'd')?;
            let u = field_u8(decoded, b'u')?;
            let (low, high) = if decoded.opcode == Opcode::V6_vcombine_tmp {
                (field_u8(decoded, b'v')?, Some(u))
            } else {
                (u, None)
            };
            Some((DecodedInsn::VTemp { dst, low, high }, false))
        }
        // ---- HVX vector loads/stores (vmem / vmemu) ----
        // Aligned loads (`vL32b`); `:nt` is a cache hint with no architectural
        // effect. `ai` = vmem(Rt+#s4), `pi` = vmem(Rt++#s4), `ppu` = vmem(Rt++Mu).
        Opcode::V6_vL32b_ai | Opcode::V6_vL32b_nt_ai => vmem_load(decoded, VAddr::Ai, true),
        Opcode::V6_vL32b_pi | Opcode::V6_vL32b_nt_pi => vmem_load(decoded, VAddr::Pi, true),
        Opcode::V6_vL32b_ppu | Opcode::V6_vL32b_nt_ppu => vmem_load(decoded, VAddr::Ppu, true),
        // Unaligned loads (`vL32Ub` / `vmemu`).
        Opcode::V6_vL32Ub_ai => vmem_load(decoded, VAddr::Ai, false),
        Opcode::V6_vL32Ub_pi => vmem_load(decoded, VAddr::Pi, false),
        Opcode::V6_vL32Ub_ppu => vmem_load(decoded, VAddr::Ppu, false),
        // `cur` loads commit the value to Vd (and forward it within the packet);
        // `tmp` loads do NOT commit (scratch, forward-only) — same loaded data.
        // `:nt` is just a hint, so the `nt_cur`/`nt_tmp` forms behave identically.
        Opcode::V6_vL32b_cur_ai | Opcode::V6_vL32b_nt_cur_ai => {
            vmem_load_full(decoded, VAddr::Ai, true, VLoadMode::Current, None)
        }
        Opcode::V6_vL32b_cur_pi | Opcode::V6_vL32b_nt_cur_pi => {
            vmem_load_full(decoded, VAddr::Pi, true, VLoadMode::Current, None)
        }
        Opcode::V6_vL32b_cur_ppu | Opcode::V6_vL32b_nt_cur_ppu => {
            vmem_load_full(decoded, VAddr::Ppu, true, VLoadMode::Current, None)
        }
        Opcode::V6_vL32b_tmp_ai | Opcode::V6_vL32b_nt_tmp_ai => {
            vmem_load_full(decoded, VAddr::Ai, true, VLoadMode::Temporary, None)
        }
        Opcode::V6_vL32b_tmp_pi | Opcode::V6_vL32b_nt_tmp_pi => {
            vmem_load_full(decoded, VAddr::Pi, true, VLoadMode::Temporary, None)
        }
        Opcode::V6_vL32b_tmp_ppu | Opcode::V6_vL32b_nt_tmp_ppu => {
            vmem_load_full(decoded, VAddr::Ppu, true, VLoadMode::Temporary, None)
        }
        // Scalar-predicated loads (`if (Pv[!]) Vd[.cur|.tmp] = vmem(...)`). The
        // predicate operand is field `v`; on a false predicate the load is
        // cancelled (no register write, no post-increment) — handled by the
        // executor via the load's `pred` field. Plain (non-cur/tmp) predicated
        // loads commit; `.cur` commits; `.tmp` does not.
        Opcode::V6_vL32b_pred_ai | Opcode::V6_vL32b_nt_pred_ai => {
            vmem_load_pred(decoded, VAddr::Ai, true, true, VLoadMode::Normal)
        }
        Opcode::V6_vL32b_pred_pi | Opcode::V6_vL32b_nt_pred_pi => {
            vmem_load_pred(decoded, VAddr::Pi, true, true, VLoadMode::Normal)
        }
        Opcode::V6_vL32b_pred_ppu | Opcode::V6_vL32b_nt_pred_ppu => {
            vmem_load_pred(decoded, VAddr::Ppu, true, true, VLoadMode::Normal)
        }
        Opcode::V6_vL32b_npred_ai | Opcode::V6_vL32b_nt_npred_ai => {
            vmem_load_pred(decoded, VAddr::Ai, true, false, VLoadMode::Normal)
        }
        Opcode::V6_vL32b_npred_pi | Opcode::V6_vL32b_nt_npred_pi => {
            vmem_load_pred(decoded, VAddr::Pi, true, false, VLoadMode::Normal)
        }
        Opcode::V6_vL32b_npred_ppu | Opcode::V6_vL32b_nt_npred_ppu => {
            vmem_load_pred(decoded, VAddr::Ppu, true, false, VLoadMode::Normal)
        }
        Opcode::V6_vL32b_cur_pred_ai | Opcode::V6_vL32b_nt_cur_pred_ai => {
            vmem_load_pred(decoded, VAddr::Ai, true, true, VLoadMode::Current)
        }
        Opcode::V6_vL32b_cur_pred_pi | Opcode::V6_vL32b_nt_cur_pred_pi => {
            vmem_load_pred(decoded, VAddr::Pi, true, true, VLoadMode::Current)
        }
        Opcode::V6_vL32b_cur_pred_ppu | Opcode::V6_vL32b_nt_cur_pred_ppu => {
            vmem_load_pred(decoded, VAddr::Ppu, true, true, VLoadMode::Current)
        }
        Opcode::V6_vL32b_cur_npred_ai | Opcode::V6_vL32b_nt_cur_npred_ai => {
            vmem_load_pred(decoded, VAddr::Ai, true, false, VLoadMode::Current)
        }
        Opcode::V6_vL32b_cur_npred_pi | Opcode::V6_vL32b_nt_cur_npred_pi => {
            vmem_load_pred(decoded, VAddr::Pi, true, false, VLoadMode::Current)
        }
        Opcode::V6_vL32b_cur_npred_ppu | Opcode::V6_vL32b_nt_cur_npred_ppu => {
            vmem_load_pred(decoded, VAddr::Ppu, true, false, VLoadMode::Current)
        }
        Opcode::V6_vL32b_tmp_pred_ai | Opcode::V6_vL32b_nt_tmp_pred_ai => {
            vmem_load_pred(decoded, VAddr::Ai, true, true, VLoadMode::Temporary)
        }
        Opcode::V6_vL32b_tmp_pred_pi | Opcode::V6_vL32b_nt_tmp_pred_pi => {
            vmem_load_pred(decoded, VAddr::Pi, true, true, VLoadMode::Temporary)
        }
        Opcode::V6_vL32b_tmp_pred_ppu | Opcode::V6_vL32b_nt_tmp_pred_ppu => {
            vmem_load_pred(decoded, VAddr::Ppu, true, true, VLoadMode::Temporary)
        }
        Opcode::V6_vL32b_tmp_npred_ai | Opcode::V6_vL32b_nt_tmp_npred_ai => {
            vmem_load_pred(decoded, VAddr::Ai, true, false, VLoadMode::Temporary)
        }
        Opcode::V6_vL32b_tmp_npred_pi | Opcode::V6_vL32b_nt_tmp_npred_pi => {
            vmem_load_pred(decoded, VAddr::Pi, true, false, VLoadMode::Temporary)
        }
        Opcode::V6_vL32b_tmp_npred_ppu | Opcode::V6_vL32b_nt_tmp_npred_ppu => {
            vmem_load_pred(decoded, VAddr::Ppu, true, false, VLoadMode::Temporary)
        }
        // Unaligned post-inc-by-Mu store (`vS32Ub_ppu` + ai/pi already below).
        Opcode::V6_vS32Ub_ppu => vmem_store(decoded, VAddr::Ppu, false),
        // Aligned stores (`vS32b`); `:nt` hint only.
        Opcode::V6_vS32b_ai | Opcode::V6_vS32b_nt_ai => vmem_store(decoded, VAddr::Ai, true),
        Opcode::V6_vS32b_pi | Opcode::V6_vS32b_nt_pi => vmem_store(decoded, VAddr::Pi, true),
        Opcode::V6_vS32b_ppu | Opcode::V6_vS32b_nt_ppu => vmem_store(decoded, VAddr::Ppu, true),
        Opcode::V6_vS32Ub_ai => vmem_store(decoded, VAddr::Ai, false),
        Opcode::V6_vS32Ub_pi => vmem_store(decoded, VAddr::Pi, false),
        // Scalar-predicated vector stores: if (Pv[!]) vmem(...) = Vs.
        Opcode::V6_vS32b_pred_ai => vmem_store_pred(decoded, VAddr::Ai, true, Some(true)),
        Opcode::V6_vS32b_npred_ai => vmem_store_pred(decoded, VAddr::Ai, true, Some(false)),
        Opcode::V6_vS32b_pred_pi => vmem_store_pred(decoded, VAddr::Pi, true, Some(true)),
        Opcode::V6_vS32b_npred_pi => vmem_store_pred(decoded, VAddr::Pi, true, Some(false)),
        Opcode::V6_vS32b_pred_ppu | Opcode::V6_vS32b_nt_pred_ppu => {
            vmem_store_pred(decoded, VAddr::Ppu, true, Some(true))
        }
        Opcode::V6_vS32b_npred_ppu | Opcode::V6_vS32b_nt_npred_ppu => {
            vmem_store_pred(decoded, VAddr::Ppu, true, Some(false))
        }
        Opcode::V6_vS32b_nt_pred_ai => vmem_store_pred(decoded, VAddr::Ai, true, Some(true)),
        Opcode::V6_vS32b_nt_npred_ai => vmem_store_pred(decoded, VAddr::Ai, true, Some(false)),
        Opcode::V6_vS32b_nt_pred_pi => vmem_store_pred(decoded, VAddr::Pi, true, Some(true)),
        Opcode::V6_vS32b_nt_npred_pi => vmem_store_pred(decoded, VAddr::Pi, true, Some(false)),
        // Unaligned predicated stores (`vS32Ub_[n]pred_*`).
        Opcode::V6_vS32Ub_pred_ai => vmem_store_pred(decoded, VAddr::Ai, false, Some(true)),
        Opcode::V6_vS32Ub_npred_ai => vmem_store_pred(decoded, VAddr::Ai, false, Some(false)),
        Opcode::V6_vS32Ub_pred_pi => vmem_store_pred(decoded, VAddr::Pi, false, Some(true)),
        Opcode::V6_vS32Ub_npred_pi => vmem_store_pred(decoded, VAddr::Pi, false, Some(false)),
        Opcode::V6_vS32Ub_pred_ppu => vmem_store_pred(decoded, VAddr::Ppu, false, Some(true)),
        Opcode::V6_vS32Ub_npred_ppu => vmem_store_pred(decoded, VAddr::Ppu, false, Some(false)),
        // Byte-masked vector stores: if (Qv[!]) vmem(...) = Vs.
        Opcode::V6_vS32b_qpred_ai | Opcode::V6_vS32b_nt_qpred_ai => {
            vmem_store_q(decoded, VAddr::Ai, true)
        }
        Opcode::V6_vS32b_nqpred_ai | Opcode::V6_vS32b_nt_nqpred_ai => {
            vmem_store_q(decoded, VAddr::Ai, false)
        }
        Opcode::V6_vS32b_qpred_pi | Opcode::V6_vS32b_nt_qpred_pi => {
            vmem_store_q(decoded, VAddr::Pi, true)
        }
        Opcode::V6_vS32b_nqpred_pi | Opcode::V6_vS32b_nt_nqpred_pi => {
            vmem_store_q(decoded, VAddr::Pi, false)
        }
        Opcode::V6_vS32b_qpred_ppu | Opcode::V6_vS32b_nt_qpred_ppu => {
            vmem_store_q(decoded, VAddr::Ppu, true)
        }
        Opcode::V6_vS32b_nqpred_ppu | Opcode::V6_vS32b_nt_nqpred_ppu => {
            vmem_store_q(decoded, VAddr::Ppu, false)
        }
        // New-value vector store `vmem(...) = V.new`: the source is the vector
        // produced earlier in the packet (or the gather scratch). `:nt` hint only.
        Opcode::V6_vS32b_new_ai | Opcode::V6_vS32b_nt_new_ai => {
            vmem_store_new(decoded, VAddr::Ai, None)
        }
        Opcode::V6_vS32b_new_pi | Opcode::V6_vS32b_nt_new_pi => {
            vmem_store_new(decoded, VAddr::Pi, None)
        }
        Opcode::V6_vS32b_new_ppu | Opcode::V6_vS32b_nt_new_ppu => {
            vmem_store_new(decoded, VAddr::Ppu, None)
        }
        Opcode::V6_vS32b_new_pred_ai | Opcode::V6_vS32b_nt_new_pred_ai => {
            vmem_store_new(decoded, VAddr::Ai, Some(true))
        }
        Opcode::V6_vS32b_new_npred_ai | Opcode::V6_vS32b_nt_new_npred_ai => {
            vmem_store_new(decoded, VAddr::Ai, Some(false))
        }
        Opcode::V6_vS32b_new_pred_pi | Opcode::V6_vS32b_nt_new_pred_pi => {
            vmem_store_new(decoded, VAddr::Pi, Some(true))
        }
        Opcode::V6_vS32b_new_npred_pi | Opcode::V6_vS32b_nt_new_npred_pi => {
            vmem_store_new(decoded, VAddr::Pi, Some(false))
        }
        Opcode::V6_vS32b_new_pred_ppu | Opcode::V6_vS32b_nt_new_pred_ppu => {
            vmem_store_new(decoded, VAddr::Ppu, Some(true))
        }
        Opcode::V6_vS32b_new_npred_ppu | Opcode::V6_vS32b_nt_new_npred_ppu => {
            vmem_store_new(decoded, VAddr::Ppu, Some(false))
        }
        // Store-release barrier `vmem(...):scatter_release` (no vector source).
        Opcode::V6_vS32b_srls_ai => vmem_store_srls(decoded, VAddr::Ai),
        Opcode::V6_vS32b_srls_pi => vmem_store_srls(decoded, VAddr::Pi),
        Opcode::V6_vS32b_srls_ppu => vmem_store_srls(decoded, VAddr::Ppu),
        // ---- HVX V65 scatter (vscatter) ----
        // esz, off_pair, add, predicated.
        Opcode::V6_vscattermw => vscatter(decoded, 4, false, false, false),
        Opcode::V6_vscattermh => vscatter(decoded, 2, false, false, false),
        Opcode::V6_vscattermhw => vscatter(decoded, 2, true, false, false),
        Opcode::V6_vscattermw_add => vscatter(decoded, 4, false, true, false),
        Opcode::V6_vscattermh_add => vscatter(decoded, 2, false, true, false),
        Opcode::V6_vscattermhw_add => vscatter(decoded, 2, true, true, false),
        Opcode::V6_vscattermwq => vscatter(decoded, 4, false, false, true),
        Opcode::V6_vscattermhq => vscatter(decoded, 2, false, false, true),
        Opcode::V6_vscattermhwq => vscatter(decoded, 2, true, false, true),
        // ---- HVX V65 gather (vgather) ----
        Opcode::V6_vgathermw => vgather(decoded, 4, false, false),
        Opcode::V6_vgathermh => vgather(decoded, 2, false, false),
        Opcode::V6_vgathermhw => vgather(decoded, 2, true, false),
        Opcode::V6_vgathermwq => vgather(decoded, 4, false, true),
        Opcode::V6_vgathermhq => vgather(decoded, 2, false, true),
        Opcode::V6_vgathermhwq => vgather(decoded, 2, true, true),
        _ => None,
    }
}
