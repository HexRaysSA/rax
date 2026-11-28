//! Offline adapters for named exports missing from older x64 GameOS DLLs.

use super::{LoadError, ModuleKind, Proc, SlotKind, SymRef, WinArch, dynamic, load_dll_from};
use crate::user::windows::{
    hle::{Api, ApiResult, Arg::*, Conv::Stdcall, Ctx, Flow, Value},
    layout::{KUSER_SHARED_DATA, kuser},
    memory::Mem,
    nt::status::STATUS_NO_MEMORY,
};

static DSP_CONNECT: Api = Api {
    name: "chad.dll!XDspConnectWithMaximumStreamLimit",
    args: &[Ptr, I32, I32, I32, I32, Ptr],
    conv: Stdcall,
    imp: dsp_connect,
};

static TITLE_OS_INFORMATION: Api = Api {
    name: "xpal.dll!XpalGetTitleOsInformation",
    args: &[],
    conv: Stdcall,
    imp: title_os_information,
};

pub(super) fn missing_export(p: &Proc, module: usize, symbol: &SymRef) -> Option<&'static Api> {
    let module = &p.modules.list[module];
    if !p.cfg.gameos_analysis
        || p.arch != WinArch::X64
        || !matches!(module.kind, ModuleKind::Native)
    {
        return None;
    }
    let SymRef::Name(name, _) = symbol else {
        return None;
    };
    match name.as_slice() {
        b"XDspConnectWithMaximumStreamLimit" if module.name.eq_ignore_ascii_case("chad.dll") => {
            Some(&DSP_CONNECT)
        }
        b"XpalGetTitleOsInformation" if module.name.eq_ignore_ascii_case("xpal.dll") => {
            Some(&TITLE_OS_INFORMATION)
        }
        _ => None,
    }
}

pub(super) fn bind(p: &mut Proc, owner: usize, api: &'static Api) -> Result<u64, LoadError> {
    let host = load_dll_from(p, "kernelbase.dll", None)?;
    dynamic::dependency(p, owner, host);
    if let Some(address) = p.traps.address_of(api) {
        return Ok(address);
    }
    p.traps
        .append(p.modules.list[host].text, SlotKind::Api(api))
        .ok_or_else(|| {
            LoadError::new(
                STATUS_NO_MEMORY,
                format!("no free trap slot for {}", api.name),
            )
        })
}

fn dsp_connect(c: &mut Ctx) -> ApiResult {
    let output = c.ptr(5)?;
    if output == 0 {
        return Flow::ret(0x8000_4003); // E_POINTER
    }
    let buffer = c.ptr(0)?;
    let bytes = c.u32(1)?;
    let channels = c.u32(4)?;
    c.mem().w64(output, 0)?;
    if buffer == 0 || !(0x1_0000..=0x1f40_0000).contains(&bytes) || !matches!(channels, 1 | 2) {
        return Flow::ret(0x8007_0057); // E_INVALIDARG
    }
    Flow::ret(0x8007_0002) // HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)
}

fn title_os_information(c: &mut Ctx) -> ApiResult {
    let mem = c.mem();
    let major = mem.u16(KUSER_SHARED_DATA + kuser::NT_MAJOR_VERSION)?;
    let minor = mem.u16(KUSER_SHARED_DATA + kuser::NT_MINOR_VERSION)?;
    let build = mem.u16(KUSER_SHARED_DATA + kuser::NT_BUILD_NUMBER)?;
    let packed = (u64::from(major) << 48) | (u64::from(minor) << 32) | (u64::from(build) << 16);
    Ok(Flow::Ret(Value::I64(packed)))
}
