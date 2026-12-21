//! Application suspend/resume and resource constraint registrations.

use std::collections::BTreeMap;

use rax_core::error::MemoryAccessKind;

use super::super::{
    hle::{ApiResult, Arg::Ptr, Conv::Stdcall, Ctx, Export, Flow},
    memory::MemFault,
    nt::error::{ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY},
};

pub(super) static EXPORTS: &[Export] = &[
    Export::func(
        "RegisterAppStateChangeNotification",
        Stdcall,
        &[Ptr, Ptr, Ptr],
        |c| register(c, Kind::Suspension),
    ),
    Export::func(
        "UnregisterAppStateChangeNotification",
        Stdcall,
        &[Ptr],
        |c| unregister(c, Kind::Suspension),
    ),
    Export::func(
        "RegisterAppConstrainedChangeNotification",
        Stdcall,
        &[Ptr, Ptr, Ptr],
        |c| register(c, Kind::ResourceConstraint),
    ),
    Export::func(
        "UnregisterAppConstrainedChangeNotification",
        Stdcall,
        &[Ptr],
        |c| unregister(c, Kind::ResourceConstraint),
    ),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Suspension,
    ResourceConstraint,
}

/// Registrations remain dormant when the guest has no application lifecycle publisher.
#[derive(Default)]
pub(crate) struct AppNotifications {
    registrations: BTreeMap<u64, Kind>,
}

fn register(c: &mut Ctx, kind: Kind) -> ApiResult {
    let (routine, context, output) = (c.ptr(0)?, c.ptr(1)?, c.ptr(2)?);
    if routine == 0 || output == 0 {
        return Flow::ret(ERROR_INVALID_PARAMETER.into());
    }
    let width = c.psize();
    c.mem()
        .probe(output, width as usize, MemoryAccessKind::Write)
        .map_err(|fault| MemFault {
            addr: fault.address,
            write: true,
        })?;

    let heap = c.p.process_heap;
    let Some(registration) = c.p.heaps.alloc(&mut c.p.vm, heap, 2 * width, false) else {
        return Flow::ret(ERROR_NOT_ENOUGH_MEMORY.into());
    };
    let result = c
        .write_ptr(registration, routine)
        .and_then(|()| c.write_ptr(registration + width, context))
        .and_then(|()| c.write_ptr(output, registration));
    if let Err(fault) = result {
        let _ = c.p.heaps.free(heap, registration);
        return Err(fault.into());
    }
    c.p.app_notifications
        .registrations
        .insert(registration, kind);
    Flow::ret(0)
}

fn unregister(c: &mut Ctx, kind: Kind) -> ApiResult {
    let registration = c.ptr(0)?;
    let registrations = &mut c.p.app_notifications.registrations;
    if registrations.get(&registration) == Some(&kind) {
        registrations.remove(&registration);
        let _ = c.p.heaps.free(c.p.process_heap, registration);
    }
    Flow::void()
}
