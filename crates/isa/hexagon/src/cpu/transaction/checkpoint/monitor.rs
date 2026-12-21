//! Encode and decode the exact version selected before removing clock envelopes.
//! HS005 stores array rows, HS006 additionally stores physical origins.
//! HS007 stores a full hardware image when a thread is waiting or off.
//! HS008 additionally carries nonempty L1 data or unified tag arrays.
//! HS009 uses the full HS008 shape during a global operation's drain.
//! HS010 additionally records core topology and pending peer requests.
//! HS011 carries the four live HVX files and optional HS010 thread state.
//! HS012 adds the attached Monitor peripherals, including the issued image.
use super::*;
use crate::hardware::{
    SystemFile, ThreadFile, hvx,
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
        || tag == CORE_TAG
        || tag == VECTOR_TAG
        || tag == BOARD_TAG
}

pub(super) fn encode(
    hw: &Hardware,
    issued: Option<&Hardware>,
    current: &CurrentImage,
    pending_guest: bool,
) -> (
    &'static [u8; 8],
    std::result::Result<Vec<u8>, uklad::error::EncodeError>,
) {
    // A peer can clear the last live register while a device request
    // holds a nonzero entry file. Retain the distinction from old HS010.
    let entry = issued.map(|old| (&old.system, old.threads.as_deref().expect("shared issue")));
    if let Some(board) = hw.devices.as_deref() {
        let files = hw.hvx.each_ref().map(Option::as_deref);
        let old = issued.and_then(|v| v.devices.as_deref());
        (
            BOARD_TAG,
            rax_core::codec::serialize_limited(
                &(hw, hw.threads.as_deref(), entry, files, board, old, current),
                MAX_PAYLOAD,
            ),
        )
    } else if hw.hvx.iter().any(Option::is_some)
        || issued.is_some_and(|old| old.hvx.iter().any(Option::is_some))
    {
        let files = hw.hvx.each_ref().map(Option::as_deref);
        (
            VECTOR_TAG,
            rax_core::codec::serialize_limited(
                &(hw, hw.threads.as_deref(), entry, files, current),
                MAX_PAYLOAD,
            ),
        )
    } else if let Some(threads) = hw.threads.as_deref() {
        // Admitted S inputs and translations can differ from the live core
        // after another thread runs during a device continuation.
        (
            CORE_TAG,
            rax_core::codec::serialize_limited(&(hw, threads, entry, current), MAX_PAYLOAD),
        )
    } else if hw.global_active() || hw.tags.present() {
        (
            if hw.global_active() {
                GLOBAL_TAG
            } else {
                CACHE_TAG
            },
            rax_core::codec::serialize_limited(&(hw, current), MAX_PAYLOAD),
        )
    } else if hw.idle() || hw.icache.has_demand(hw.read(29) as u8) {
        (
            if hw.idle() { IDLE_TAG } else { FETCH_TAG },
            rax_core::codec::serialize_limited(
                &(&hw.system, &hw.guest, &hw.icache, current),
                MAX_PAYLOAD,
            ),
        )
    } else if hw.icache.present() {
        (
            ICACHE_TAG,
            rax_core::codec::serialize_limited(
                &(&hw.system, &hw.guest, &hw.icache.lines, current),
                MAX_PAYLOAD,
            ),
        )
    } else if hw.guest != [0; 4] || pending_guest {
        (
            GUEST_TAG,
            rax_core::codec::serialize_limited(&(&hw.system, &hw.guest, current), MAX_PAYLOAD),
        )
    } else {
        (
            HARDWARE_TAG,
            rax_core::codec::serialize_limited(&(&hw.system, current), MAX_PAYLOAD),
        )
    }
}

pub(super) fn restore(
    tag: &[u8],
    payload: &[u8],
    isa: HexagonIsa,
) -> Result<(Box<Hardware>, Option<Box<Hardware>>, CurrentImage)> {
    let mut issued = None;
    let (mut hw, cpu): (Box<Hardware>, CurrentImage) = if tag == HARDWARE_V1_TAG {
        let (banks, cpu) =
            rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
        let hw = Hardware::from_registers(banks)
            .ok_or_else(|| invalid("locked legacy hardware image"))?;
        (Box::new(hw), cpu)
    } else if tag == CORE_TAG || tag == VECTOR_TAG || tag == BOARD_TAG {
        type Entry = Option<(Box<SystemFile>, Box<ThreadFile>)>;
        let mut issued_board = None;
        let (hw, entry, cpu) = if tag == BOARD_TAG {
            type Board = Box<rax_devices_hexagon::subsystem::Subsystem>;
            let (mut hw, threads, entry, files, board, old, cpu): (
                Box<Hardware>,
                Option<Box<ThreadFile>>,
                Entry,
                [Option<Box<hvx::Registers>>; hvx::CONTEXTS],
                Board,
                Option<Board>,
                CurrentImage,
            ) = rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            if entry.is_some() != old.is_some()
                || files
                    .iter()
                    .flatten()
                    .any(|file| **file == hvx::Registers::ZERO)
            {
                return Err(invalid("invalid Monitor device or vector state"));
            }
            hw.threads = threads;
            hw.hvx = files.map(|file| file.map(std::sync::Arc::from));
            hw.devices = Some(board);
            issued_board = old;
            (hw, entry, cpu)
        } else if tag == VECTOR_TAG {
            let (mut hw, threads, entry, files, cpu): (
                Box<Hardware>,
                Option<Box<ThreadFile>>,
                Entry,
                [Option<Box<hvx::Registers>>; hvx::CONTEXTS],
                CurrentImage,
            ) = rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            if !hw.has_hvx()
                || files
                    .iter()
                    .flatten()
                    .any(|file| **file == hvx::Registers::ZERO)
                || (entry.is_none() && files.iter().all(Option::is_none))
            {
                return Err(invalid("invalid HVX context file"));
            }
            hw.threads = threads;
            hw.hvx = files.map(|file| file.map(std::sync::Arc::from));
            (hw, entry, cpu)
        } else {
            let (mut hw, threads, entry, cpu): (
                Box<Hardware>,
                Box<ThreadFile>,
                Entry,
                CurrentImage,
            ) = rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            hw.threads = Some(threads);
            (hw, entry, cpu)
        };
        if entry.is_some() != (hw.threads.is_some() && cpu.core.initial.is_some()) {
            return Err(invalid("shared issue phase differs"));
        }
        if let Some((system, threads)) = entry {
            let mut old = hw.clone();
            old.devices = issued_board;
            old.system = *system;
            old.threads = Some(threads);
            if !hw.valid(isa)
                || !old.valid(isa)
                || old.idle()
                || old.thread_mask() != hw.thread_mask()
                // A peer may change IMASK and STID.PRIO while a
                // device transaction is suspended. STID.ID stays private.
                || (0..16).any(|s| match s {
                    10 => false,
                    2 => (old.read(2) ^ hw.read(2)) & !0xff_0000 != 0,
                    _ => old.read(s) != hw.read(s),
                })
            {
                return Err(invalid("invalid shared packet inputs"));
            }
            issued = Some(old);
        }
        (hw, cpu)
    } else if tag == CACHE_TAG || tag == GLOBAL_TAG {
        rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
    } else if tag == FETCH_TAG || tag == IDLE_TAG {
        let (system, guest, icache, cpu): (Box<SystemFile>, [u32; 4], Array, CurrentImage) =
            rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
        (
            Box::new(Hardware {
                threads: None,
                hvx: Default::default(),
                devices: None,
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
                rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
            } else if tag == GUEST_TAG {
                let (system, guest, cpu) =
                    rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                        .map_err(invalid)?;
                (system, guest, Vec::new(), cpu)
            } else {
                let (system, cpu) = rax_core::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                    .map_err(invalid)?;
                (system, [0; 4], Vec::new(), cpu)
            };
        (
            Box::new(Hardware {
                threads: None,
                hvx: Default::default(),
                devices: None,
                system: *system,
                guest,
                icache: Array::maintained(lines),
                tags: Default::default(),
            }),
            cpu,
        )
    };
    let shared_format = tag == CORE_TAG || tag == VECTOR_TAG || tag == BOARD_TAG;
    if !shared_format
        && ((tag == GLOBAL_TAG) != hw.global_active() || hw.global_active() && hw.idle())
    {
        return Err(invalid(
            "global L2 activity differs from checkpoint version",
        ));
    }
    let full = tag == CACHE_TAG || tag == GLOBAL_TAG || shared_format;
    if !shared_format && tag != GLOBAL_TAG && (tag == CACHE_TAG) != hw.tags.present() {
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
    if !hw.valid(isa)
        || !issued
            .as_deref()
            .unwrap_or(&hw)
            .matches_clocks(&cpu.core.registers.c)
    {
        return Err(invalid("invalid hardware register file"));
    }
    // The public state is the entry image until a suspended packet
    // retires. Uncommitted vector results belong exclusively to that packet.
    let regs = cpu.core.initial.as_deref().unwrap_or(&cpu.core.registers);
    let index = hw.vector_index();
    if tag != VECTOR_TAG && tag != BOARD_TAG {
        // Older versions only carried the selected file.
        hw.seed_vectors(index, regs);
    } else if issued.is_none() && !hw.vectors(index).matches(regs) {
        return Err(invalid("HVX projection differs from selected context"));
    }
    if let Some(old) = issued.as_deref_mut() {
        old.seed_vectors(index, regs);
    }
    Ok((hw, issued, cpu))
}
