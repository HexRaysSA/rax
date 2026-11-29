//! Win32 queries for the portable Windows guest's locale defaults.

use super::super::hle::{ApiResult, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use super::super::memory::Mem;
use super::super::nt::error::{
    ERROR_CANNOT_COPY, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER,
};

pub(super) static EXPORTS: &[Export] = &[
    Export::func("GetUserDefaultGeoName", Stdcall, &[Ptr, I32], geo_name),
    Export::func(
        "GetUserDefaultLocaleName",
        Stdcall,
        &[Ptr, I32],
        locale_name,
    ),
    Export::func("LocaleNameToLCID", Stdcall, &[Ptr, I32], locale_id),
];

pub(super) static KERNEL32_FORWARDS: &[Export] = &[
    Export::forward("GetUserDefaultGeoName", "KERNELBASE.GetUserDefaultGeoName"),
    Export::forward(
        "GetUserDefaultLocaleName",
        "KERNELBASE.GetUserDefaultLocaleName",
    ),
    Export::forward("LocaleNameToLCID", "KERNELBASE.LocaleNameToLCID"),
];

const LOCALE_NAME_MAX_LENGTH: usize = 85;
const LOCALE_ALLOW_NEUTRAL_NAMES: u32 = 0x0800_0000;
const INVARIANT: u64 = 0x007f;
const ENGLISH: u64 = 0x0009;
const ENGLISH_US: u64 = 0x0409;
const LOCALE_NAME: &[u16] = &[
    b'e' as u16,
    b'n' as u16,
    b'-' as u16,
    b'U' as u16,
    b'S' as u16,
];
// The native GameOS fallback when there is no user region record.
const WORLD: &[u16] = &[b'0' as u16, b'0' as u16, b'1' as u16];

fn geo_name(c: &mut Ctx) -> ApiResult {
    let output = c.ptr(0)?;
    let capacity = c.u32(1)? as i32;
    if capacity < 0 || (capacity > 0 && output == 0) {
        return fail(c, ERROR_INVALID_PARAMETER);
    }
    let required = WORLD.len() + 1;
    if capacity != 0 {
        if (capacity as usize) < required {
            return fail(c, ERROR_INSUFFICIENT_BUFFER);
        }
        c.mem().put_wstr(output, WORLD)?;
    }
    Flow::ret(required as u64)
}

fn locale_name(c: &mut Ctx) -> ApiResult {
    let output = c.ptr(0)?;
    let capacity = c.u32(1)? as i32;
    if capacity < 0 {
        return fail(c, ERROR_INVALID_PARAMETER);
    }
    let required = LOCALE_NAME.len() + 1;
    if (capacity as usize) < required {
        if capacity > 0 {
            c.mem()
                .put_wstr(output, &LOCALE_NAME[..capacity as usize - 1])?;
        }
        return fail(c, ERROR_CANNOT_COPY);
    }
    c.mem().put_wstr(output, LOCALE_NAME)?;
    Flow::ret(required as u64)
}

fn locale_id(c: &mut Ctx) -> ApiResult {
    let input = c.ptr(0)?;
    let flags = c.u32(1)?;
    if flags & !LOCALE_ALLOW_NEUTRAL_NAMES != 0 {
        return fail(c, ERROR_INVALID_PARAMETER);
    }
    if input == 0 {
        return Flow::ret(ENGLISH_US);
    }
    let units = c.mem().wstr(input, LOCALE_NAME_MAX_LENGTH)?;
    let Ok(name) = String::from_utf16(&units) else {
        return fail(c, ERROR_INVALID_PARAMETER);
    };
    let lcid = match name.to_ascii_lowercase().as_str() {
        "" => INVARIANT,
        "en" if flags == LOCALE_ALLOW_NEUTRAL_NAMES => ENGLISH,
        "en" | "en-us" | "!x-sys-default-locale" => ENGLISH_US,
        _ => return fail(c, ERROR_INVALID_PARAMETER),
    };
    Flow::ret(lcid)
}

fn fail(c: &mut Ctx, error: u32) -> ApiResult {
    c.set_last_error(error)?;
    Flow::ret(0)
}
