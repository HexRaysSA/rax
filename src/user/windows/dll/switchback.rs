//! Direct-pointer SwitchBack branches for the standalone x64 GameOS guest.

use crate::user::windows::hle::{ApiResult, Archs, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use crate::user::windows::memory::{Mem, MemFault};

pub(super) static EXPORTS: &[Export] = &[Export::func(
    "SbSelectProcedure",
    Stdcall,
    &[I32, I32, Ptr, I32],
    select_procedure,
)
.only(Archs::X64)];

const WINDOWS_10: [u8; 16] = [
    0x12, 0x7a, 0x0f, 0x8e, 0xb3, 0xbf, 0xe8, 0x4f, 0xb9, 0xa5, 0x48, 0xfd, 0x50, 0xa1, 0x5a, 0x9a,
];

fn field(address: u64, displacement: u64) -> Result<u64, MemFault> {
    address.checked_add(displacement).ok_or(MemFault {
        addr: address,
        write: false,
    })
}

fn select_procedure(c: &mut Ctx) -> ApiResult {
    let (table, index) = (c.ptr(2)?, u64::from(c.u32(3)?));
    if !c.p.cfg.gameos_analysis || c.p.cfg.version.major != 10 {
        return Err(c.unsupported("SwitchBack outside the Windows 10 GameOS profile"));
    }
    let mem = c.mem();
    if mem.u32(table)? != u32::from_le_bytes(*b"kLsE") || mem.u32(field(table, 4)?)? != 0x0100_0000
    {
        return Err(c.unsupported("SwitchBack scenario table format"));
    }
    let cache = mem.u64(field(table, 8)?)?;
    let scenarios = mem.u64(field(table, 0x18)?)?;
    if index >= u64::from(mem.u32(field(cache, 0x0c)?)?) || index >= u64::from(mem.u32(scenarios)?)
    {
        return Flow::ret(0);
    }
    let scenario = mem.u64(field(scenarios, 8 + index * 8)?)?;
    if scenario == 0 {
        return Flow::ret(0);
    }
    // GameOS NTDLL uses 128-byte branch records and gives the first GUID
    // match precedence over the first branch marked as the default. The
    // standalone guest has no activated SwitchBack manifest context.
    let branches = mem.u32(field(scenario, 0x44)?)?;
    if branches > 128 {
        return Err(c.unsupported("SwitchBack branch count exceeds the analysis limit"));
    }
    let mut selected = None;
    let mut fallback = None;
    for index in 0..u64::from(branches) {
        let branch = field(scenario, 0x48 + index * 0x80)?;
        let mut ids = [0; 64];
        mem.rd(field(branch, 0x30)?, &mut ids)?;
        if ids.chunks_exact(16).any(|id| id == WINDOWS_10) {
            selected = Some(branch);
            break;
        }
        if fallback.is_none() && mem.u32(field(branch, 0x20)?)? != 0 {
            fallback = Some(branch);
        }
    }
    let Some(branch) = selected.or(fallback) else {
        return Flow::ret(0);
    };
    if mem.u32(field(branch, 0x10)?)? != 1 {
        return Err(c.unsupported("SwitchBack branch requires procedure resolution"));
    }
    Flow::ret(mem.u64(field(branch, 8)?)?)
}
