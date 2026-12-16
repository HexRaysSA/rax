//! Optional envelope around an otherwise unchanged CPU record. Reset
//! controls use the original wire format, including older hardware images.
use super::*;
use crate::isa::hexagon::HexagonDma;

const DMA_TAG: &[u8; 8] = b"RAXHD001";

fn permitted(cpu: &HexagonVcpu) -> bool {
    cpu.hardware.is_some() && Hardware::revision(cpu._isa) >= 0x68
}

pub(super) fn encode(cpu: &HexagonVcpu, mut data: Vec<u8>) -> Result<Vec<u8>> {
    if cpu.dma == HexagonDma::default() {
        return Ok(data);
    }
    let control = cpu.dma.configuration(2);
    if !permitted(cpu) || HexagonDma::with_control(control) != Some(cpu.dma) {
        return Err(invalid("unrepresentable DMA state"));
    }
    if data.len() + 12 > MAX_PAYLOAD + 8 {
        return Err(invalid("DMA record exceeds budget"));
    }
    let mut record = Vec::with_capacity(data.len() + 12);
    record.extend_from_slice(DMA_TAG);
    record.extend_from_slice(&control.to_le_bytes());
    record.append(&mut data);
    Ok(record)
}

pub(super) fn decode(data: &[u8]) -> Result<(HexagonDma, &[u8])> {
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
    if engine != HexagonDma::default() && !permitted(cpu) {
        return Err(invalid("DMA unavailable in this execution profile"));
    }
    Ok((engine, inner))
}
