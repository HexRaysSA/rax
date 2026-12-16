//! Encode and decode the exact version selected before removing clock envelopes.
//! HS005 stores array rows, HS006 additionally stores physical origins.
//! HS007 stores a full hardware image when a thread is waiting or off.
//! HS008 additionally carries nonempty L1 data or unified tag arrays.
//! HS009 uses the full HS008 shape during a global operation's drain.
use super::*;
use crate::isa::hexagon::hardware::{
    SystemFile,
    icache::{Array, Line},
};

pub(super) fn image(data: &[u8]) -> bool {
    data.starts_with(HARDWARE_TAG)
        || data.starts_with(HARDWARE_V1_TAG)
        || data.starts_with(GUEST_TAG)
        || data.get(..8).is_some_and(array_image)
        || data.starts_with(BUS_TAG)
}

pub(super) fn array_image(tag: &[u8]) -> bool {
    tag == ICACHE_TAG
        || tag == FETCH_TAG
        || tag == IDLE_TAG
        || tag == CACHE_TAG
        || tag == GLOBAL_TAG
}

pub(super) fn encode(
    hw: &Hardware,
    current: &CurrentImage,
    pending_guest: bool,
) -> (
    &'static [u8; 8],
    std::result::Result<Vec<u8>, uklad::error::EncodeError>,
) {
    if hw.global_active() || hw.tags.present() {
        (
            if hw.global_active() {
                GLOBAL_TAG
            } else {
                CACHE_TAG
            },
            crate::codec::serialize_limited(&(hw, current), MAX_PAYLOAD),
        )
    } else if hw.idle() || hw.icache.has_demand(hw.read(29) as u8) {
        (
            if hw.idle() { IDLE_TAG } else { FETCH_TAG },
            crate::codec::serialize_limited(
                &(&hw.system, &hw.guest, &hw.icache, current),
                MAX_PAYLOAD,
            ),
        )
    } else if hw.icache.present() {
        (
            ICACHE_TAG,
            crate::codec::serialize_limited(
                &(&hw.system, &hw.guest, &hw.icache.lines, current),
                MAX_PAYLOAD,
            ),
        )
    } else if hw.guest != [0; 4] || pending_guest {
        (
            GUEST_TAG,
            crate::codec::serialize_limited(&(&hw.system, &hw.guest, current), MAX_PAYLOAD),
        )
    } else {
        (
            HARDWARE_TAG,
            crate::codec::serialize_limited(&(&hw.system, current), MAX_PAYLOAD),
        )
    }
}

pub(super) fn restore(
    tag: &[u8],
    payload: &[u8],
    isa: HexagonIsa,
) -> Result<(Box<Hardware>, CurrentImage)> {
    let (hw, cpu): (Box<Hardware>, CurrentImage) = if tag == HARDWARE_V1_TAG {
        let (banks, cpu) =
            crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
        let hw = Hardware::from_registers(banks)
            .ok_or_else(|| invalid("locked legacy hardware image"))?;
        (Box::new(hw), cpu)
    } else if tag == CACHE_TAG || tag == GLOBAL_TAG {
        crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
    } else if tag == FETCH_TAG || tag == IDLE_TAG {
        let (system, guest, icache, cpu): (Box<SystemFile>, [u32; 4], Array, CurrentImage) =
            crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
        (
            Box::new(Hardware {
                system: *system,
                guest,
                icache,
                tags: Default::default(),
            }),
            cpu,
        )
    } else {
        let (system, guest, lines, cpu): (Box<SystemFile>, [u32; 4], Vec<Line>, CurrentImage) =
            if tag == ICACHE_TAG {
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
            } else if tag == GUEST_TAG {
                let (system, guest, cpu) =
                    crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                        .map_err(invalid)?;
                (system, guest, Vec::new(), cpu)
            } else {
                let (system, cpu) = crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                    .map_err(invalid)?;
                (system, [0; 4], Vec::new(), cpu)
            };
        (
            Box::new(Hardware {
                system: *system,
                guest,
                icache: Array::maintained(lines),
                tags: Default::default(),
            }),
            cpu,
        )
    };
    if (tag == GLOBAL_TAG) != hw.global_active() || hw.global_active() && hw.idle() {
        return Err(invalid(
            "global L2 activity differs from checkpoint version",
        ));
    }
    let full = tag == CACHE_TAG || tag == GLOBAL_TAG;
    if tag != GLOBAL_TAG && (tag == CACHE_TAG) != hw.tags.present() {
        return Err(invalid("cache tag version differs"));
    }
    if (!full && (tag == IDLE_TAG) != hw.idle())
        || hw.idle() && (cpu.core.initial.is_some() || cpu.core.halted)
    {
        return Err(invalid(
            "hardware run state differs from checkpoint version",
        ));
    }
    if tag != IDLE_TAG
        && !full
        && ((tag == ICACHE_TAG || tag == FETCH_TAG) != hw.icache.present()
            || (tag == FETCH_TAG) != hw.icache.has_demand(hw.read(29) as u8))
    {
        return Err(invalid("instruction cache version differs"));
    }
    if !hw.valid(isa) || !hw.matches_clocks(&cpu.core.registers.c) {
        return Err(invalid("invalid hardware register file"));
    }
    Ok((hw, cpu))
}
