//! Intel 82371AB PIIX4 Power Management (`00:01.3`) ACPI I/O registers and
//! APM SMI command/status ports (`0xB2`/`0xB3`).
//!
//! Decodes a dynamically relocatable 64-byte ACPI PM I/O block (`PMBA` from
//! `00:01.3` config `0x40..=0x43` gated by `PMREGMISC[0]` at `0x80`):
//! - `+0x00`: `PM1_STS` (u16, RW1C)
//! - `+0x02`: `PM1_EN`  (u16, RW)
//! - `+0x04`: `PM1_CNT` (u16, RW; `SCI_EN = bit 0`, `SLP_TYP = bits 12:10`, `SLP_EN = bit 13`)
//! - `+0x08`: `PM_TMR`  (u32, RO; 3.579545 MHz monotonic counter from `TimingContext`)
//! - `+0x20`: `GPE0_STS` (u16, RW1C)
//! - `+0x22`: `GPE0_EN`  (u16, RW)
//! - `+0x28`: `GLBCTL` / `SMI_EN` (u32, RW)
//!
//! Also handles legacy APM ports `0xB2` (`SMI_CMD`) and `0xB3` (`APM_STS`):
//! writing `ACPI_ENABLE` (`0xF1`) sets `PM1_CNT.SCI_EN = 1`; writing
//! `ACPI_DISABLE` (`0xF0`) clears `PM1_CNT.SCI_EN = 0`.

use rax_core::time::Instant;
use serde::{Deserialize, Serialize};

/// Canonical QEMU i440FX/PIIX4 ACPI PM I/O base address.
pub const DEFAULT_PM_BASE: u16 = 0x0600;
/// Width of the PIIX4 ACPI PM I/O register block (64 bytes).
pub const PM_IO_LEN: u16 = 0x40;
/// PIIX4 ACPI PM timer frequency (3.579545 MHz).
pub const PM_TMR_HZ: u128 = 3_579_545;

/// APM SMI command / status I/O ports.
pub const APM_CNT_PORT: u16 = 0x00B2;
pub const APM_STS_PORT: u16 = 0x00B3;

/// FADT `ACPI_ENABLE` / `ACPI_DISABLE` values written to `SMI_CMD` (`0xB2`).
pub const ACPI_ENABLE_CMD: u8 = 0xF1;
pub const ACPI_DISABLE_CMD: u8 = 0xF0;

/// ACPI SCI IRQ pin on PIIX4 (`00:01.3` interrupt line = 9).
pub const SCI_IRQ: u8 = 9;

const PM1_CNT_SCI_EN: u16 = 1 << 0;
const PM1_CNT_SLP_EN: u16 = 1 << 13;
const PM1_CNT_SLP_TYP_SHIFT: u16 = 10;
const PM1_CNT_SLP_TYP_MASK: u16 = 0x7;

/// Serializable checkpoint state for [`Piix4Pm`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Piix4PmCheckpoint {
    pub pm_base: u16,
    pub pm_io_enabled: bool,
    pub pm1_sts: u16,
    pub pm1_en: u16,
    pub pm1_cnt: u16,
    pub gpe0_sts: u16,
    pub gpe0_en: u16,
    pub smi_en: u32,
    pub apm_cnt: u8,
    pub apm_sts: u8,
    pub timer_value: u32,
}

/// Intel 82371AB PIIX4 Power Management I/O block + APM SMI controller.
pub struct Piix4Pm {
    pm_base: u16,
    pm_io_enabled: bool,
    pm1_sts: u16,
    pm1_en: u16,
    pm1_cnt: u16,
    gpe0_sts: u16,
    gpe0_en: u16,
    smi_en: u32,
    apm_cnt: u8,
    apm_sts: u8,
    epoch: Instant,
    epoch_vm_nanos: Option<u64>,
    timer_offset: u32,
}

impl Default for Piix4Pm {
    fn default() -> Self {
        Self::new()
    }
}

impl Piix4Pm {
    pub fn new() -> Self {
        Self {
            pm_base: DEFAULT_PM_BASE,
            pm_io_enabled: true,
            pm1_sts: 0,
            pm1_en: 0,
            pm1_cnt: 0,
            gpe0_sts: 0,
            gpe0_en: 0,
            smi_en: 0,
            apm_cnt: 0,
            apm_sts: 0,
            epoch: Instant::now(),
            epoch_vm_nanos: rax_core::timing::TimingContext::current().map(|c| c.elapsed_nanos()),
            timer_offset: 0,
        }
    }

    /// Reset registers on hard platform reset.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Update `PMBA` and `PMIOSE` from `00:01.3` PCI configuration space bytes.
    pub fn update_from_pci_config(&mut self, cfg: &[u8; 256]) {
        let pmba = u16::from_le_bytes([cfg[0x40], cfg[0x41]]) & 0xFFC0;
        let enabled = (cfg[0x80] & 0x01) != 0;
        self.pm_base = pmba;
        self.pm_io_enabled = enabled;
    }

    pub fn pm_base(&self) -> u16 {
        self.pm_base
    }

    pub fn pm_io_enabled(&self) -> bool {
        self.pm_io_enabled
    }

    /// True when `port` falls inside APM (`0xB2..=0xB3`) or the active PM I/O window.
    pub fn owns_port(&self, port: u16) -> bool {
        if matches!(port, APM_CNT_PORT | APM_STS_PORT) {
            return true;
        }
        self.pm_io_enabled
            && self.pm_base != 0
            && port >= self.pm_base
            && port < self.pm_base.saturating_add(PM_IO_LEN)
    }

    /// Current 32-bit 3.579545 MHz ACPI PM timer counter.
    pub fn pm_timer(&self) -> u32 {
        let nanos = if let (Some(base), Some(clock)) = (
            self.epoch_vm_nanos,
            rax_core::timing::TimingContext::current(),
        ) {
            clock.elapsed_nanos().wrapping_sub(base)
        } else {
            self.epoch.elapsed().as_nanos() as u64
        };
        let ticks = ((u128::from(nanos) * PM_TMR_HZ) / 1_000_000_000u128) as u32;
        self.timer_offset.wrapping_add(ticks)
    }

    /// True if SCI (IRQ 9) should currently be asserted.
    pub fn has_sci(&self) -> bool {
        (self.pm1_cnt & PM1_CNT_SCI_EN) != 0
            && (((self.pm1_sts & self.pm1_en) != 0) || ((self.gpe0_sts & self.gpe0_en) != 0))
    }

    /// Width-preserving read from APM or ACPI PM ports. Returns `true` if handled.
    pub fn read_port(&self, port: u16, out: &mut [u8]) -> bool {
        if port == APM_CNT_PORT && out.len() == 1 {
            out[0] = self.apm_cnt;
            return true;
        }
        if port == APM_STS_PORT && out.len() == 1 {
            out[0] = self.apm_sts;
            return true;
        }
        if !self.pm_io_enabled
            || self.pm_base == 0
            || port < self.pm_base
            || port >= self.pm_base.saturating_add(PM_IO_LEN)
        {
            return false;
        }
        let base_off = port - self.pm_base;
        // Sample timer once so 32-bit reads are atomic and monotonic.
        let tmr = self.pm_timer();
        for (i, byte) in out.iter_mut().enumerate() {
            let off = base_off.wrapping_add(i as u16);
            *byte = match off {
                0x00 => (self.pm1_sts & 0xFF) as u8,
                0x01 => (self.pm1_sts >> 8) as u8,
                0x02 => (self.pm1_en & 0xFF) as u8,
                0x03 => (self.pm1_en >> 8) as u8,
                0x04 => (self.pm1_cnt & 0xFF) as u8,
                0x05 => (self.pm1_cnt >> 8) as u8,
                0x08..=0x0B => tmr.to_le_bytes()[(off - 0x08) as usize],
                0x20 => (self.gpe0_sts & 0xFF) as u8,
                0x21 => (self.gpe0_sts >> 8) as u8,
                0x22 => (self.gpe0_en & 0xFF) as u8,
                0x23 => (self.gpe0_en >> 8) as u8,
                0x28..=0x2B => self.smi_en.to_le_bytes()[(off - 0x28) as usize],
                _ => 0,
            };
        }
        true
    }

    /// Width-preserving write to APM or ACPI PM ports.
    /// Returns `(handled, s5_shutdown_triggered)`.
    pub fn write_port(&mut self, port: u16, data: &[u8]) -> (bool, bool) {
        if port == APM_CNT_PORT && !data.is_empty() {
            let cmd = data[0];
            self.apm_cnt = cmd;
            if cmd == ACPI_ENABLE_CMD {
                self.pm1_cnt |= PM1_CNT_SCI_EN;
            } else if cmd == ACPI_DISABLE_CMD {
                self.pm1_cnt &= !PM1_CNT_SCI_EN;
            }
            return (true, false);
        }
        if port == APM_STS_PORT && !data.is_empty() {
            self.apm_sts = data[0];
            return (true, false);
        }
        if !self.pm_io_enabled
            || self.pm_base == 0
            || port < self.pm_base
            || port >= self.pm_base.saturating_add(PM_IO_LEN)
        {
            return (false, false);
        }
        let base_off = port - self.pm_base;
        let mut shutdown = false;

        // Check full 16-bit PM1_CNT write atomically for SLP_EN + SLP_TYP (S5).
        if base_off == 0x04 && data.len() >= 2 {
            let val = u16::from_le_bytes([data[0], data[1]]);
            self.pm1_cnt = val & !PM1_CNT_SLP_EN;
            let slp_typ = (val >> PM1_CNT_SLP_TYP_SHIFT) & PM1_CNT_SLP_TYP_MASK;
            if (val & PM1_CNT_SLP_EN) != 0 && matches!(slp_typ, 0 | 5) {
                shutdown = true;
            }
            return (true, shutdown);
        }

        for (i, &byte) in data.iter().enumerate() {
            let off = base_off.wrapping_add(i as u16);
            match off {
                0x00 => self.pm1_sts &= !u16::from(byte),
                0x01 => self.pm1_sts &= !(u16::from(byte) << 8),
                0x02 => self.pm1_en = (self.pm1_en & 0xFF00) | u16::from(byte),
                0x03 => self.pm1_en = (self.pm1_en & 0x00FF) | (u16::from(byte) << 8),
                0x04 => self.pm1_cnt = (self.pm1_cnt & 0xFF00) | u16::from(byte),
                0x05 => {
                    let val = (self.pm1_cnt & 0x00FF) | (u16::from(byte) << 8);
                    self.pm1_cnt = val & !PM1_CNT_SLP_EN;
                    let slp_typ = (val >> PM1_CNT_SLP_TYP_SHIFT) & PM1_CNT_SLP_TYP_MASK;
                    if (val & PM1_CNT_SLP_EN) != 0 && matches!(slp_typ, 0 | 5) {
                        shutdown = true;
                    }
                }
                0x20 => self.gpe0_sts &= !u16::from(byte),
                0x21 => self.gpe0_sts &= !(u16::from(byte) << 8),
                0x22 => self.gpe0_en = (self.gpe0_en & 0xFF00) | u16::from(byte),
                0x23 => self.gpe0_en = (self.gpe0_en & 0x00FF) | (u16::from(byte) << 8),
                0x28..=0x2B => {
                    let mut raw = self.smi_en.to_le_bytes();
                    raw[(off - 0x28) as usize] = byte;
                    self.smi_en = u32::from_le_bytes(raw);
                }
                _ => {}
            }
        }
        (true, shutdown)
    }

    pub fn checkpoint_state(&self) -> Piix4PmCheckpoint {
        Piix4PmCheckpoint {
            pm_base: self.pm_base,
            pm_io_enabled: self.pm_io_enabled,
            pm1_sts: self.pm1_sts,
            pm1_en: self.pm1_en,
            pm1_cnt: self.pm1_cnt,
            gpe0_sts: self.gpe0_sts,
            gpe0_en: self.gpe0_en,
            smi_en: self.smi_en,
            apm_cnt: self.apm_cnt,
            apm_sts: self.apm_sts,
            timer_value: self.pm_timer(),
        }
    }

    pub fn restore_checkpoint_state(&mut self, ckpt: Piix4PmCheckpoint) {
        self.pm_base = ckpt.pm_base;
        self.pm_io_enabled = ckpt.pm_io_enabled;
        self.pm1_sts = ckpt.pm1_sts;
        self.pm1_en = ckpt.pm1_en;
        self.pm1_cnt = ckpt.pm1_cnt;
        self.gpe0_sts = ckpt.gpe0_sts;
        self.gpe0_en = ckpt.gpe0_en;
        self.smi_en = ckpt.smi_en;
        self.apm_cnt = ckpt.apm_cnt;
        self.apm_sts = ckpt.apm_sts;
        self.timer_offset = ckpt.timer_value;
        self.epoch = Instant::now();
        self.epoch_vm_nanos = rax_core::timing::TimingContext::current().map(|c| c.elapsed_nanos());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smi_cmd_enables_sci_and_pm1_cnt_triggers_s5_shutdown() {
        let mut pm = Piix4Pm::new();
        let mut buf = [0u8; 2];
        assert!(pm.read_port(0x0604, &mut buf));
        assert_eq!(u16::from_le_bytes(buf) & PM1_CNT_SCI_EN, 0);

        // ACPI_ENABLE (0xF1) via SMI_CMD (0xB2) sets SCI_EN = 1.
        assert_eq!(
            pm.write_port(APM_CNT_PORT, &[ACPI_ENABLE_CMD]),
            (true, false)
        );
        assert!(pm.read_port(0x0604, &mut buf));
        assert_eq!(u16::from_le_bytes(buf) & PM1_CNT_SCI_EN, PM1_CNT_SCI_EN);

        // ACPI S5 (SLP_EN | SLP_TYP=0 -> 0x2000) triggers shutdown.
        assert_eq!(
            pm.write_port(0x0604, &0x2000u16.to_le_bytes()),
            (true, true)
        );
        // Relocating PMBA via 00:01.3 config moves active decode window.
        let mut cfg = [0u8; 256];
        cfg[0x40..0x42].copy_from_slice(&0xB001u16.to_le_bytes());
        cfg[0x80] = 0x01;
        pm.update_from_pci_config(&cfg);
        assert!(!pm.read_port(0x0608, &mut [0u8; 4]));
        let mut tmr = [0u8; 4];
        assert!(pm.read_port(0xB008, &mut tmr));
    }
}
