//! Jazelle CP14 registers and checkpoint validation.

/// ARM926EJ-S Jazelle Identity Register (`MRC p14, 7, Rt, c0, c0, 0`):
/// Implementer `0x41` (ARM), Subarchitecture `0x1`, Architecture `0x1` (Jazelle DBX v1).
pub const ARM926_JIDR: u32 = 0x4101_1010;

/// JOSCR.CD disables User-mode JIDR reads and configuration writes.
pub const JOSCR_CD: u32 = 1 << 0;
/// JOSCR.CV indicates that the hardware configuration is valid (DDI 0100I A2-64).
pub const JOSCR_CV: u32 = 1 << 1;
pub const JOSCR_MASK: u32 = JOSCR_CD | JOSCR_CV;

/// JMCR.JE enables the Jazelle extension.
pub const JMCR_JE: u32 = 1 << 0;
pub const JMCR_MASK: u32 = JMCR_JE;

/// CP14 (`opc1 = 7`) Jazelle DBX coprocessor state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct JazelleState {
    /// `JIDR` (`c0, c0, 0`): Jazelle Identity Register (read-only).
    pub jidr: u32,
    /// `JOSCR` (`c1, c0, 0`): Jazelle OS Control Register (privileged RW).
    pub joscr: u32,
    /// `JMCR` (`c2, c0, 0`): Jazelle Main Configuration Register (privileged RW, User write-only when `JOSCR.CD == 0`).
    pub jmcr: u32,
}

impl Default for JazelleState {
    fn default() -> Self {
        Self::new()
    }
}

impl JazelleState {
    /// Reset state for ARM926EJ-S Jazelle DBX v1.
    #[inline]
    pub const fn new() -> Self {
        Self {
            jidr: ARM926_JIDR,
            joscr: 0,
            jmcr: 0,
        }
    }

    /// Returns `true` when all CP14 Jazelle registers hold their reset values.
    #[inline]
    pub const fn is_reset_default(&self) -> bool {
        self.jidr == ARM926_JIDR && self.joscr == 0 && self.jmcr == 0
    }

    /// `JMCR.JE == 1` (Jazelle Enable).
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.jmcr & JMCR_JE) != 0
    }

    /// `JOSCR.CV == 1` (Configuration Valid).
    #[inline]
    pub const fn config_valid(&self) -> bool {
        (self.joscr & JOSCR_CV) != 0
    }

    /// `JOSCR.CD == 1` (User-mode `JMCR` access disabled).
    #[inline]
    pub const fn user_config_disabled(&self) -> bool {
        (self.joscr & JOSCR_CD) != 0
    }

    /// Legacy snapshots used incompatible meanings for bit 1 in both
    /// control registers. Only inactive, reset saves can be read unchanged.
    pub fn validate_saved(self, j_bits: u8, legacy: bool) -> Result<(), &'static str> {
        if legacy && (self.joscr != 0 || self.jmcr != 0 || j_bits != 0) {
            return Err("legacy Jazelle state requires a fresh boot");
        }
        if self.joscr & !JOSCR_MASK != 0 || self.jmcr & !JMCR_MASK != 0 {
            return Err("invalid Jazelle control register bits");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_state_requires_both_controls_and_execution_state_to_be_reset() {
        let mut state = JazelleState::new();
        assert!(state.validate_saved(0, true).is_ok());
        assert!(state.validate_saved(1, true).is_err());

        state.jmcr = JMCR_JE;
        assert!(state.validate_saved(0, true).is_err());
        assert!(state.validate_saved(0, false).is_ok());

        state.joscr = 1 << 2;
        assert!(state.validate_saved(0, false).is_err());
    }
}
