//! Serializable control snapshot for Standard VGA + Bochs VBE DISPI.

use serde::{Deserialize, Serialize};

use super::vbe::VbeDispi;
use super::{
    ATTR_REG_COUNT, CRTC_REG_COUNT, DAC_ENTRIES, DacComponent, DacEntry, GC_REG_COUNT,
    SEQ_REG_COUNT, Vga,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VgaCheckpoint {
    pub stdvga_mode: bool,
    pub crtc_index: u8,
    pub crtc_regs: [u8; CRTC_REG_COUNT],
    pub seq_index: u8,
    pub seq_regs: [u8; SEQ_REG_COUNT],
    pub gc_index: u8,
    pub gc_regs: [u8; GC_REG_COUNT],
    pub attr_index: u8,
    pub attr_regs: [u8; ATTR_REG_COUNT],
    pub attr_flip_flop: bool,
    pub attr_palette_enable: bool,
    pub misc_output: u8,
    pub feature_control: u8,
    pub vga_enable: u8,
    pub dac_palette: Vec<DacEntry>,
    pub dac_pel_mask: u8,
    pub dac_write_index: u8,
    pub dac_read_index: u8,
    pub dac_write_component: u8,
    pub dac_read_component: u8,
    pub dac_write_latch: DacEntry,
    pub input_status_1_toggle: u8,
    pub latch: [u8; 4],
    pub vbe: VbeDispi,
}

fn encode_comp(c: DacComponent) -> u8 {
    match c {
        DacComponent::Red => 0,
        DacComponent::Green => 1,
        DacComponent::Blue => 2,
    }
}

fn decode_comp(v: u8) -> Option<DacComponent> {
    match v {
        0 => Some(DacComponent::Red),
        1 => Some(DacComponent::Green),
        2 => Some(DacComponent::Blue),
        _ => None,
    }
}

impl Vga {
    pub fn checkpoint_state(&self) -> VgaCheckpoint {
        VgaCheckpoint {
            stdvga_mode: self.stdvga_mode,
            crtc_index: self.crtc_index,
            crtc_regs: self.crtc_regs,
            seq_index: self.seq_index,
            seq_regs: self.seq_regs,
            gc_index: self.gc_index,
            gc_regs: self.gc_regs,
            attr_index: self.attr_index,
            attr_regs: self.attr_regs,
            attr_flip_flop: self.attr_flip_flop,
            attr_palette_enable: self.attr_palette_enable,
            misc_output: self.misc_output,
            feature_control: self.feature_control,
            vga_enable: self.vga_enable,
            dac_palette: self.dac_palette.to_vec(),
            dac_pel_mask: self.dac_pel_mask,
            dac_write_index: self.dac_write_index,
            dac_read_index: self.dac_read_index,
            dac_write_component: encode_comp(self.dac_write_component),
            dac_read_component: encode_comp(self.dac_read_component),
            dac_write_latch: self.dac_write_latch,
            input_status_1_toggle: self.input_status_1_toggle,
            latch: self.latch,
            vbe: self.vbe.clone(),
        }
    }

    pub fn restore_checkpoint_state(
        &mut self,
        ckpt: VgaCheckpoint,
        vram: Vec<u8>,
    ) -> Result<(), &'static str> {
        if ckpt.dac_palette.len() != DAC_ENTRIES {
            return Err("invalid VGA DAC palette length");
        }
        let wcomp =
            decode_comp(ckpt.dac_write_component).ok_or("invalid VGA DAC write component")?;
        let rcomp = decode_comp(ckpt.dac_read_component).ok_or("invalid VGA DAC read component")?;
        self.stdvga_mode = ckpt.stdvga_mode;
        self.crtc_index = ckpt.crtc_index;
        self.crtc_regs = ckpt.crtc_regs;
        self.seq_index = ckpt.seq_index;
        self.seq_regs = ckpt.seq_regs;
        self.gc_index = ckpt.gc_index;
        self.gc_regs = ckpt.gc_regs;
        self.attr_index = ckpt.attr_index;
        self.attr_regs = ckpt.attr_regs;
        self.attr_flip_flop = ckpt.attr_flip_flop;
        self.attr_palette_enable = ckpt.attr_palette_enable;
        self.misc_output = ckpt.misc_output;
        self.feature_control = ckpt.feature_control;
        self.vga_enable = ckpt.vga_enable;
        self.dac_palette.copy_from_slice(&ckpt.dac_palette);
        self.dac_pel_mask = ckpt.dac_pel_mask;
        self.dac_write_index = ckpt.dac_write_index;
        self.dac_read_index = ckpt.dac_read_index;
        self.dac_write_component = wcomp;
        self.dac_read_component = rcomp;
        self.dac_write_latch = ckpt.dac_write_latch;
        self.input_status_1_toggle = ckpt.input_status_1_toggle;
        self.latch = ckpt.latch;
        self.vbe = ckpt.vbe;
        self.vram = vram;
        Ok(())
    }
}
