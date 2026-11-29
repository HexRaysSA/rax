//! x64 compiler stack-probe entry point.

use crate::user::mm::PAGE_SIZE;
use crate::user::windows::context::ExceptionRecord;
use crate::user::windows::hle::{ApiErr, ApiResult, Archs, Conv::Custom, Ctx, Export, Flow};
use crate::user::windows::layout::offsets;
use crate::user::windows::memory::{Mem, MemFault};
use crate::user::windows::nt::status::STATUS_STACK_OVERFLOW;
use crate::user::windows::process::stack::{Growth, grow, prepare};

pub(super) static EXPORTS: &[Export] =
    &[Export::func("__chkstk", Custom, &[], chkstk).only(Archs::X64)];

fn chkstk(c: &mut Ctx) -> ApiResult {
    let caller_sp = c.entry_sp.checked_add(8).ok_or(MemFault {
        addr: c.entry_sp,
        write: false,
    })?;
    // The native helper saves R10 and R11 below its return address before
    // initiating read probes. Account for guard faults in that scratch area.
    let scratch = c.entry_sp.checked_sub(16).ok_or(MemFault {
        addr: c.entry_sp,
        write: true,
    })?;
    prepare(c.p, c.t, scratch, 16).map_err(|fault| fault.into_api(c.entry_pc))?;
    let target = caller_sp.saturating_sub(c.t.cpu.gpr(0));
    let mut probe = c.mem().u64(c.t.teb + offsets(c.arch()).teb_stack_limit)?;
    if target < probe {
        let target_page = target & !(PAGE_SIZE - 1);
        loop {
            probe = probe.checked_sub(PAGE_SIZE).ok_or(MemFault {
                addr: probe,
                write: false,
            })?;
            if let Err(fault) = c.mem().u8(probe) {
                let page = probe & !(PAGE_SIZE - 1);
                if c.t.stack_limit.checked_sub(PAGE_SIZE) != Some(page)
                    || page < c.t.stack_alloc
                    || page >= c.t.stack_base
                    || !c.p.vm.take_guard(probe)
                {
                    return Err(fault.into());
                }
                match grow(c.p, c.t, probe)? {
                    Growth::Grown => c.mem().u8(probe)?,
                    Growth::Overflow => {
                        return Err(ApiErr::Raise(ExceptionRecord::new(
                            STATUS_STACK_OVERFLOW,
                            c.entry_pc,
                            vec![0, probe],
                        )));
                    }
                    Growth::NotStack => return Err(fault.into()),
                };
            }
            if target_page >= probe {
                break;
            }
        }
    }
    // The caller performs the frame allocation. Keep its size in RAX and
    // preserve the argument registers used by the interrupted prologue.
    c.t.cpu.set_sp(caller_sp);
    c.t.cpu.set_pc(c.ret_addr);
    Ok(Flow::Done)
}
