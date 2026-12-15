//! Format 11 uses the stable C profile IDs. System coprocessors already
//! live in the backend image. User contexts carry only implemented banks.

use super::{CpuState, RaxStatus, Reader, Writer};
use crate::arch::RAX_MODE_THUMB;
use crate::arm32_profile::{RaxArm32Config, decode, encode_profile};
use crate::vcpu::Vcpu;
use rax_engine::isa::arm::aarch32::{
    jazelle::JazelleState, profile::Aarch32CoreProfile, xscale::XscaleState,
};

pub(super) struct SavedProfile {
    pub profile: Aarch32CoreProfile,
    pub board: u32,
    pub ext: Option<(JazelleState, XscaleState)>,
}

pub(super) fn write(
    w: &mut Writer,
    profile: Aarch32CoreProfile,
    board: u32,
    vcpu: &Vcpu,
    user: bool,
) -> Result<(), RaxStatus> {
    let (id, features) = encode_profile(Some(profile));
    w.u32(id);
    w.u32(features);
    w.u32(board);
    if user && (profile.has_jazelle_dbx() || profile.has_xscale_acc0()) {
        let (jazelle, xscale) = vcpu.aarch32_prev6_ext().ok_or(RaxStatus::Format)?;
        let bytes = if profile.has_jazelle_dbx() {
            rax_engine::codec::serialize(&jazelle)
        } else {
            rax_engine::codec::serialize(&xscale)
        }
        .map_err(|_| RaxStatus::Format)?;
        w.u32(bytes.len() as u32);
        w.bytes(&bytes);
    }
    Ok(())
}

pub(super) fn read(
    r: &mut Reader<'_>,
    user: bool,
    mode: u32,
    cpu: &CpuState,
) -> Option<SavedProfile> {
    let config = RaxArm32Config {
        size: 32,
        profile: r.u32()?,
        features: r.u32()?,
        board: r.u32()?,
        reserved: [0; 4],
    };
    let (Some(profile), board) = decode(config)? else {
        return None;
    };
    let CpuState::Aarch32(state) = cpu else {
        return None;
    };
    let thumb = state.regs.cpsr & (1 << 5) != 0;
    let jazelle = state.regs.cpsr & (1 << 24) != 0;
    if encode_profile(Some(profile)) != (config.profile, config.features)
        || (!profile.has_thumb1() && (thumb || mode & RAX_MODE_THUMB != 0))
        || (jazelle && (!profile.has_jazelle_dbx() || thumb))
    {
        return None;
    }
    let ext = if user && (profile.has_jazelle_dbx() || profile.has_xscale_acc0()) {
        let length = r.u32()? as usize;
        let bytes = r.take(length)?;
        if profile.has_jazelle_dbx() {
            let j = rax_engine::codec::deserialize_limited::<JazelleState, 256>(bytes).ok()?;
            j.validate_saved(u8::from(jazelle), false).ok()?;
            if j.jidr != JazelleState::new().jidr {
                return None;
            }
            Some((j, XscaleState::default()))
        } else {
            let x = rax_engine::codec::deserialize_limited::<XscaleState, 256>(bytes).ok()?;
            x.validate_saved(profile.isa).ok()?;
            Some((
                JazelleState {
                    jidr: 0,
                    joscr: 0,
                    jmcr: 0,
                },
                x,
            ))
        }
    } else {
        None
    };
    Some(SavedProfile {
        profile,
        board,
        ext,
    })
}
