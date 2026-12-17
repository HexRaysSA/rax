//! Host selection of the software AArch32 / pre-ARMv6 core profile (`ARMv4`..=`ARMv8-A32`),
//! optional `VFP9-S` coprocessor (`ARM926EJ-S`), and ARM926EJ-S board metadata (ABI 1.19).

use crate::arch::RaxArch;
use crate::engine::{Engine, engine_mut, engine_ref};
use crate::{RaxStatus, guard};
use rax_engine::config::Aarch32Isa;
use rax_engine::isa::arm::aarch32::profile::Aarch32CoreProfile;

pub const RAX_ARM32_PROFILE_DEFAULT: u32 = 0;
pub const RAX_ARM32_PROFILE_V4: u32 = 1;
pub const RAX_ARM32_PROFILE_V4T: u32 = 2;
pub const RAX_ARM32_PROFILE_V5T: u32 = 3;
pub const RAX_ARM32_PROFILE_V5TE: u32 = 4;
pub const RAX_ARM32_PROFILE_V5TEJ: u32 = 5;
pub const RAX_ARM32_PROFILE_XSCALE: u32 = 6;
pub const RAX_ARM32_PROFILE_IWMMXT: u32 = 7;
pub const RAX_ARM32_PROFILE_IWMMXT2: u32 = 8;
pub const RAX_ARM32_PROFILE_V6: u32 = 9;
pub const RAX_ARM32_PROFILE_V6T2: u32 = 10;
pub const RAX_ARM32_PROFILE_V6K: u32 = 11;
pub const RAX_ARM32_PROFILE_V7A: u32 = 12;
pub const RAX_ARM32_PROFILE_V8A32: u32 = 13;

pub const RAX_ARM32_FEATURE_VFP9_S: u32 = 1 << 0;
pub const RAX_ARM32_FEATURES_SUPPORTED: u32 = RAX_ARM32_FEATURE_VFP9_S;

pub const RAX_ARM32_BOARD_NONE: u32 = 0;
pub const RAX_ARM32_BOARD_VERSATILEPB: u32 = 1;
pub const RAX_ARM32_BOARD_INTEGRATORCP: u32 = 2;

/// ABI 1.19 32-bit ARM core/board configuration; callers provide at least this 32-byte prefix.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RaxArm32Config {
    pub size: u32,
    pub profile: u32,
    pub features: u32,
    pub board: u32,
    pub reserved: [u32; 4],
}

pub(crate) fn decode(config: RaxArm32Config) -> Option<(Option<Aarch32CoreProfile>, u32)> {
    if config.features & !RAX_ARM32_FEATURES_SUPPORTED != 0 || config.reserved != [0; 4] {
        return None;
    }
    if config.board > RAX_ARM32_BOARD_INTEGRATORCP {
        return None;
    }
    let vfp9_s = config.features & RAX_ARM32_FEATURE_VFP9_S != 0;
    if vfp9_s && config.profile != RAX_ARM32_PROFILE_V5TEJ {
        return None;
    }
    let profile = match config.profile {
        RAX_ARM32_PROFILE_DEFAULT => None,
        RAX_ARM32_PROFILE_V4 => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V4)),
        RAX_ARM32_PROFILE_V4T => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V4T)),
        RAX_ARM32_PROFILE_V5T => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V5T)),
        RAX_ARM32_PROFILE_V5TE => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V5TE)),
        RAX_ARM32_PROFILE_V5TEJ => Some(Aarch32CoreProfile::arm926ejs(vfp9_s)),
        RAX_ARM32_PROFILE_XSCALE => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::Xscale)),
        RAX_ARM32_PROFILE_IWMMXT => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::Iwmmxt)),
        RAX_ARM32_PROFILE_IWMMXT2 => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::Iwmmxt2)),
        RAX_ARM32_PROFILE_V6 => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V6)),
        RAX_ARM32_PROFILE_V6T2 => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V6T2)),
        RAX_ARM32_PROFILE_V6K => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V6K)),
        RAX_ARM32_PROFILE_V7A => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V7A)),
        RAX_ARM32_PROFILE_V8A32 => Some(Aarch32CoreProfile::for_isa(Aarch32Isa::V8A32)),
        _ => return None,
    };
    if config.board != RAX_ARM32_BOARD_NONE {
        let effective = profile.unwrap_or_else(|| Aarch32CoreProfile::arm926ejs(true));
        if effective.isa != Aarch32Isa::V5TEJ {
            return None;
        }
        return Some((Some(effective), config.board));
    }
    Some((profile, config.board))
}

pub(crate) fn encode_profile(profile: Option<Aarch32CoreProfile>) -> (u32, u32) {
    let Some(p) = profile else {
        return (RAX_ARM32_PROFILE_DEFAULT, 0);
    };
    let code = match p.isa {
        Aarch32Isa::V4 => RAX_ARM32_PROFILE_V4,
        Aarch32Isa::V4T => RAX_ARM32_PROFILE_V4T,
        Aarch32Isa::V5T => RAX_ARM32_PROFILE_V5T,
        Aarch32Isa::V5TE => RAX_ARM32_PROFILE_V5TE,
        Aarch32Isa::V5TEJ => RAX_ARM32_PROFILE_V5TEJ,
        Aarch32Isa::Xscale => RAX_ARM32_PROFILE_XSCALE,
        Aarch32Isa::Iwmmxt => RAX_ARM32_PROFILE_IWMMXT,
        Aarch32Isa::Iwmmxt2 => RAX_ARM32_PROFILE_IWMMXT2,
        Aarch32Isa::V6 => RAX_ARM32_PROFILE_V6,
        Aarch32Isa::V6T2 => RAX_ARM32_PROFILE_V6T2,
        Aarch32Isa::V6K => RAX_ARM32_PROFILE_V6K,
        Aarch32Isa::V7A | Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae => RAX_ARM32_PROFILE_V7A,
        Aarch32Isa::V8A32 => RAX_ARM32_PROFILE_V8A32,
    };
    let features = if p.isa == Aarch32Isa::V5TEJ && p.has_vfp() {
        RAX_ARM32_FEATURE_VFP9_S
    } else {
        0
    };
    (code, features)
}

#[unsafe(no_mangle)]
pub extern "C" fn rax_arm32_configure(
    engine: *mut Engine,
    config: *const RaxArm32Config,
) -> RaxStatus {
    guard(|| {
        let Some(engine) = (unsafe { engine_mut(engine) }) else {
            return RaxStatus::Handle;
        };
        engine.clear_err();
        if engine.arch != RaxArch::Arm {
            return engine.fail(
                RaxStatus::Arch,
                "ARM32 profile configuration requires RAX_ARCH_ARM",
            );
        }
        if engine.is_running() {
            return engine.fail(
                RaxStatus::State,
                "cannot configure ARM32 profile while running",
            );
        }
        if config.is_null() {
            return engine.fail(
                RaxStatus::Arg,
                "ARM32 profile configuration requires a 32-byte prefix",
            );
        }
        let size = unsafe { core::ptr::read_unaligned(config.cast::<u32>()) };
        if size < 32 {
            return engine.fail(
                RaxStatus::Arg,
                "ARM32 profile configuration requires a 32-byte prefix",
            );
        }
        let Some((profile, board)) = decode(unsafe { core::ptr::read_unaligned(config) }) else {
            return engine.fail(
                RaxStatus::Arg,
                "invalid ARM32 profile, feature flags, board selector, or reserved fields",
            );
        };
        if let Some(p) = profile
            && !p.has_thumb1()
            && (engine.mode & crate::arch::RAX_MODE_THUMB != 0)
        {
            return engine.fail(
                RaxStatus::Mode,
                "ARMv4 profile does not support RAX_MODE_THUMB",
            );
        }
        let target_profile = profile.unwrap_or_else(Aarch32CoreProfile::cortex_a32_v8a32);
        match engine.vcpu.set_aarch32_core_profile(target_profile) {
            Ok(()) => {
                engine.arm32_profile = profile;
                engine.arm32_board = board;
                RaxStatus::Ok
            }
            Err(error) => engine.fail_engine(&error),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rax_arm32_get_config(
    engine: *const Engine,
    config: *mut RaxArm32Config,
) -> RaxStatus {
    guard(|| {
        let Some(engine) = (unsafe { engine_ref(engine) }) else {
            return RaxStatus::Handle;
        };
        if engine.arch != RaxArch::Arm {
            return RaxStatus::Arch;
        }
        if engine.is_running() {
            return RaxStatus::State;
        }
        if config.is_null() {
            return RaxStatus::Arg;
        }
        let size = unsafe { core::ptr::read_unaligned(config.cast::<u32>()) };
        if size < 32 {
            return RaxStatus::Arg;
        }
        let (profile, features) = encode_profile(engine.arm32_profile);
        let result = RaxArm32Config {
            size,
            profile,
            features,
            board: engine.arm32_board,
            reserved: [0; 4],
        };
        unsafe {
            core::ptr::write_unaligned(config, result);
        }
        RaxStatus::Ok
    })
}
