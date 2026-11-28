//! GDK 250405 GameConfig imports in the offline analysis profile.

use sha2::{Digest, Sha256};

use super::{
    ExportDirectory, GuestImage, LoadError, ModuleKind, PeImage, Proc, SlotKind, SymRef, WinArch,
    dynamic, load_dll_from,
};
use crate::user::windows::{
    hle::{Api, ApiResult, Arg, Arg::*, Conv::Stdcall, Ctx, Flow},
    memory::{Mem, MemFault},
    nt::status::STATUS_NO_MEMORY,
};

// The call sites and Config storage layout were verified against these exact
// x64 bytes. Public export names alone do not identify the private C++ ABI.
const RUNTIME_SHA256: [u8; 32] = [
    0x12, 0x96, 0x85, 0x48, 0x8c, 0x96, 0x49, 0x08, 0xfb, 0x34, 0x70, 0x00, 0xac, 0xc2, 0x6a, 0xb4,
    0xef, 0xdd, 0xfe, 0xc4, 0xa5, 0x03, 0x89, 0x16, 0xb4, 0xd2, 0x62, 0x3e, 0xf8, 0xcf, 0xa2, 0xec,
];
const CURRENT_CONFIG: &[u8] = b"GetCurrentPackageGameConfig";
const PARSE_STRING: &[u8] = b"ParseGameConfigString2";
const READ_FILE: &[u8] = b"ReadGameConfigFile2";
const CONFIG_TITLE_ID: u64 = 0x238;
const E_NOTIMPL: u64 = 0x8000_4001;

pub(super) fn uses_legacy_helper(
    p: &Proc,
    importer: &str,
    pe: &PeImage,
    dependency: &str,
    idx: usize,
) -> bool {
    if !p.cfg.gameos_analysis
        || p.arch != WinArch::X64
        || !importer.eq_ignore_ascii_case("xgameruntime.dll")
        || !dependency.eq_ignore_ascii_case("gameconfighelper.dll")
    {
        return false;
    }
    let module = &p.modules.list[idx];
    if !matches!(module.kind, ModuleKind::Native) {
        return false;
    }
    let image = GuestImage {
        mem: &p.space,
        base: module.base,
        size: module.size,
    };
    let Ok(Some(exports)) = ExportDirectory::read(&image, module.exports) else {
        return false;
    };
    matches!(exports.by_name(&image, CURRENT_CONFIG, None), Ok(Some(_)))
        && matches!(exports.by_name(&image, PARSE_STRING, None), Ok(None))
        && matches!(exports.by_name(&image, READ_FILE, None), Ok(None))
        && <[u8; 32]>::from(Sha256::digest(pe.bytes())) == RUNTIME_SHA256
}

pub(super) fn import(symbol: &SymRef) -> Option<&'static Api> {
    const fn api(name: &'static str, args: &'static [Arg]) -> Api {
        Api {
            name,
            args,
            conv: Stdcall,
            imp: unsupported,
        }
    }
    static GET: Api = Api {
        name: "GameConfigHelper.dll!GetCurrentPackageGameConfig",
        args: &[Ptr],
        conv: Stdcall,
        imp: get_current_config,
    };
    static PARSE: Api = api(
        "GameConfigHelper.dll!ParseGameConfigString2",
        &[Ptr, Ptr, I32, Ptr],
    );
    static FILE: Api = api(
        "GameConfigHelper.dll!ReadGameConfigFile2",
        &[Ptr, Ptr, I32, Ptr],
    );
    static STREAM: Api = api("GameConfigHelper.dll!ReadGameConfigStream", &[Ptr; 2]);
    static FULL_NAME: Api = api(
        "GameConfigHelper.dll!GetPackageFullNameFromConfig",
        &[Ptr; 2],
    );

    let SymRef::Name(name, _) = symbol else {
        return None;
    };
    match name.as_slice() {
        CURRENT_CONFIG => Some(&GET),
        PARSE_STRING => Some(&PARSE),
        READ_FILE => Some(&FILE),
        b"ReadGameConfigStream" => Some(&STREAM),
        b"GetPackageFullNameFromConfig" => Some(&FULL_NAME),
        _ => None,
    }
}

pub(super) fn bind(p: &mut Proc, importer: usize, api: &'static Api) -> Result<u64, LoadError> {
    // These slots are private to the import adapter. The helper's export
    // table and dynamic lookups retain their native behavior.
    let host = load_dll_from(p, "kernelbase.dll", None)?;
    dynamic::dependency(p, importer, host);
    if let Some(address) = p.traps.address_of(api) {
        return Ok(address);
    }
    p.traps
        .append(p.modules.list[host].text, SlotKind::Api(api))
        .ok_or_else(|| LoadError::new(STATUS_NO_MEMORY, "no free GameConfigHelper trap slot"))
}

fn unsupported(_: &mut Ctx) -> ApiResult {
    Flow::ret(E_NOTIMPL)
}

fn get_current_config(c: &mut Ctx) -> ApiResult {
    let config = c.ptr(0)?;
    if config == 0 {
        return Flow::ret(0x8000_4003); // E_POINTER
    }
    let title_id = match c.p.registry.game_config_title_id() {
        Ok(id) => id,
        Err(error) => return Flow::ret(u64::from(0x8007_0000 | error)),
    };
    write_title_id(c.mem(), config, title_id)?;
    Flow::ret(0)
}

fn write_title_id(mem: &impl Mem, config: u64, title_id: Option<[u8; 4]>) -> Result<(), MemFault> {
    // XGameGetXboxTitleId reads GameEnvironment+0x248 and +0x24c.
    // Its embedded Config starts at GameEnvironment+0x10.
    let field = config.checked_add(CONFIG_TITLE_ID).ok_or(MemFault {
        addr: config,
        write: true,
    })?;
    let mut optional = [0; 5];
    if let Some(id) = title_id {
        optional[..4].copy_from_slice(&id);
        optional[4] = 1;
    }
    mem.wr(field, &optional)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::mm::{AddressSpace, PAGE_SIZE, SpaceConfig};
    use crate::user::windows::memory::{AllocKind, VirtualMemory, prot};

    #[test]
    fn only_writes_the_new_optional_dword_and_checks_the_whole_span() {
        let limit = 1 << 32;
        let space = AddressSpace::new(SpaceConfig {
            va_limit: limit,
            arena_bytes: 8 << 20,
            reserved_phys: vec![],
        })
        .unwrap();
        let mut vm = VirtualMemory::new(space.clone(), 0x10000, limit);
        let base = vm
            .reserve(
                None,
                PAGE_SIZE,
                prot::READWRITE,
                AllocKind::Private,
                false,
                None,
            )
            .unwrap();
        vm.commit(base, PAGE_SIZE, prot::READWRITE).unwrap();
        space.wr(base, &[0xAA; 0x240]).unwrap();

        let id = [0x11, 0x22, 0x33, 0x44];
        write_title_id(&space, base, Some(id)).unwrap();
        assert_eq!(space.u64(base + 0x210).unwrap(), 0xAAAA_AAAA_AAAA_AAAA);
        assert_eq!(
            space.bytes(base + 0x237, 7).unwrap(),
            [0xAA, 0x11, 0x22, 0x33, 0x44, 1, 0xAA]
        );
        write_title_id(&space, base, None).unwrap();
        assert_eq!(
            space.bytes(base + 0x237, 7).unwrap(),
            [0xAA, 0, 0, 0, 0, 0, 0xAA]
        );

        let last_dword = base + PAGE_SIZE - 4;
        space.w32(last_dword, 0x1234_5678).unwrap();
        assert!(write_title_id(&space, last_dword - CONFIG_TITLE_ID, Some(id)).is_err());
        assert_eq!(space.u32(last_dword).unwrap(), 0x1234_5678);
        assert!(write_title_id(&space, u64::MAX, Some(id)).is_err());
    }
}
