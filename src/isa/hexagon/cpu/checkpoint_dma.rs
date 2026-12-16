//! Optional envelope around an otherwise unchanged CPU record. Reset
//! controls use the original wire format, including older hardware images.
use super::*;
use crate::isa::hexagon::HexagonDma;

const DMA_TAG: &[u8; 8] = b"RAXHD001";
const ACTIVE_TAG: &[u8; 8] = b"RAXHD002";

fn permitted(cpu: &HexagonVcpu, engine: HexagonDma) -> bool {
    Hardware::revision(cpu._isa) >= 0x68
        && (cpu.hardware.is_some() || engine.configuration(2) == 0x40)
}

pub(super) fn encode(cpu: &HexagonVcpu, mut data: Vec<u8>) -> Result<Vec<u8>> {
    if cpu.dma == HexagonDma::default() {
        return Ok(data);
    }
    let fields = cpu.dma.snapshot();
    if !permitted(cpu, cpu.dma) || HexagonDma::restore(fields) != Some(cpu.dma) {
        return Err(invalid("unrepresentable DMA state"));
    }
    let (tag, words) = if HexagonDma::with_control(fields[0]) == Some(cpu.dma) {
        (DMA_TAG, &fields[..1])
    } else {
        (ACTIVE_TAG, &fields[..])
    };
    let total = data.len() + tag.len() + words.len() * 4;
    if total > MAX_PAYLOAD + 8 {
        return Err(invalid("DMA record exceeds budget"));
    }
    let mut record = Vec::with_capacity(total);
    record.extend_from_slice(tag);
    for word in words {
        record.extend_from_slice(&word.to_le_bytes());
    }
    record.append(&mut data);
    Ok(record)
}

pub(super) fn decode(data: &[u8]) -> Result<(HexagonDma, &[u8])> {
    if let Some(rest) = data.strip_prefix(ACTIVE_TAG) {
        let (bytes, inner) = rest
            .split_first_chunk::<20>()
            .ok_or_else(|| invalid("missing DMA state"))?;
        let fields = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let engine = HexagonDma::restore(fields).ok_or_else(|| invalid("invalid DMA progress"))?;
        if data.len() > MAX_PAYLOAD + 8
            || HexagonDma::with_control(fields[0]) == Some(engine)
            || (fields[0] != 0x40 && !monitor::image(inner))
            || inner.starts_with(DMA_TAG)
            || inner.starts_with(ACTIVE_TAG)
        {
            return Err(invalid("invalid DMA envelope"));
        }
        return Ok((engine, inner));
    }
    let Some(rest) = data.strip_prefix(DMA_TAG) else {
        return Ok((HexagonDma::default(), data));
    };
    let (control, inner) = rest
        .split_first_chunk::<4>()
        .ok_or_else(|| invalid("missing DMA control"))?;
    let engine = HexagonDma::with_control(u32::from_le_bytes(*control))
        .filter(|engine| *engine != HexagonDma::default())
        .ok_or_else(|| invalid("reserved or redundant DMA control"))?;
    if data.len() > MAX_PAYLOAD + 8 || !monitor::image(inner) {
        return Err(invalid("DMA control requires one hardware image"));
    }
    Ok((engine, inner))
}

pub(super) fn restore<'a>(cpu: &HexagonVcpu, data: &'a [u8]) -> Result<(HexagonDma, &'a [u8])> {
    let (engine, inner) = decode(data)?;
    if engine != HexagonDma::default() && !permitted(cpu, engine) {
        return Err(invalid("DMA unavailable in this execution profile"));
    }
    Ok((engine, inner))
}
