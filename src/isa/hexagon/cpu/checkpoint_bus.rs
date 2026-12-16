//! HS003 adds the upper PA nibble of each physical witness and the
//! pending multiple-match event. Keep the HS002 layout for ordinary images.
use super::*;

impl WriteImage {
    pub(super) fn physical(&self) -> u64 {
        (u64::from(self.upper) << 32) | u64::from(self.address)
    }
}

pub(super) fn capture(
    cpu: &HexagonVcpu,
    image: &Image,
    right: Option<Reservation>,
) -> Result<Vec<u8>> {
    let high = right.map_or(0, |r| r.address >> 32);
    let multiple = cpu.effects.multiple.load(Ordering::Relaxed);
    if high == 0 && !multiple && image.writes.iter().all(|w| w.upper == 0) {
        return Ok(Vec::new());
    }
    if cpu.hardware.is_none()
        || high > 15
        || image.writes.len() > MAX_WRITES
        || image.writes.iter().any(|w| w.upper > 15)
        || (multiple && image.initial.is_none())
    {
        return Err(invalid("invalid hardware bus state"));
    }
    let mut prefix = vec![high as u8 | (u8::from(multiple) << 4)];
    prefix.extend_from_slice(&(image.writes.len() as u16).to_le_bytes());
    prefix.extend(image.writes.iter().map(|w| w.upper));
    Ok(prefix)
}

pub(super) fn split(extended: bool, payload: &[u8]) -> Result<(&[u8], &[u8])> {
    if !extended {
        return Ok((&[], payload));
    }
    let [flags, low, high, ..] = *payload else {
        return Err(invalid("missing physical state"));
    };
    let count = u16::from_le_bytes([low, high]) as usize;
    if count > MAX_WRITES || flags > 0x1f {
        return Err(invalid("invalid physical state"));
    }
    payload
        .split_at_checked(count + 3)
        .ok_or_else(|| invalid("truncated physical state"))
}

pub(super) fn apply(
    bus: &[u8],
    image: &mut Image,
    hardware: Option<&Hardware>,
) -> Result<(u64, bool)> {
    let Some(&flags) = bus.first() else {
        return Ok((0, false));
    };
    let upper = flags & 15;
    let multiple = flags & 16 != 0;
    let writes = &bus[3..];
    if writes.len() != image.writes.len()
        || writes.iter().any(|&v| v > 15)
        || (upper != 0 && image.reservation.is_none())
        || (flags == 0 && writes.iter().all(|&v| v == 0))
        || ((multiple || writes.iter().any(|&v| v != 0))
            && (image.initial.is_none() || !hardware.is_some_and(Hardware::mmu_enabled)))
    {
        return Err(invalid("inconsistent physical state"));
    }
    for (write, &value) in image.writes.iter_mut().zip(writes) {
        write.upper = value;
    }
    Ok((u64::from(upper) << 32, multiple))
}
