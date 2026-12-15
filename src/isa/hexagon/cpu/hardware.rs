//! Opt-in hardware reset, distinct from flat User or virtualized Guest.
use super::*;
use crate::isa::hexagon::decode::SupervisorTransfer;
use crate::isa::hexagon::hardware::{Hardware, Transfer};

impl HexagonVcpu {
    /// Start a single hardware thread in Monitor mode at the reset vector.
    pub fn new_hardware(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        isa: HexagonIsa,
        endian: Endianness,
    ) -> Self {
        let mut cpu = Self::new(id, mem, isa, endian);
        cpu.hardware = Some(Box::new(Hardware::new(isa)));
        cpu
    }

    pub fn hardware(&self) -> Option<&Hardware> {
        self.hardware.as_deref()
    }

    pub(super) fn admit_supervisor(&mut self, access: SupervisorTransfer) -> bool {
        let Some(hw) = self.hardware().filter(|hw| hw.monitor()) else {
            return false;
        };
        self.effects.supervisor = Some(Transfer::new(access, hw, &self.old_regs().r));
        true
    }

    pub(super) fn supervisor_result(
        &self,
        access: SupervisorTransfer,
        new_r: &mut [Option<u32>; 32],
    ) -> Result<()> {
        let transfer = self
            .effects
            .supervisor
            .filter(|s| s.access == access)
            .ok_or_else(|| Error::Emulator("Hexagon supervisor packet was not admitted".into()))?;
        if access.writes_gpr() {
            for half in 0..=u8::from(access.pair) {
                new_r[(access.gpr + half) as usize] = Some(transfer.system[half as usize]);
            }
        }
        Ok(())
    }

    pub(super) fn retire_hardware(&mut self) {
        if let Some(hw) = self.hardware.as_deref_mut() {
            let config = hw.read(18);
            if let Some(transfer) = self.effects.supervisor {
                transfer.publish(hw);
            }
            hw.retire(config);
            self.regs.c[14] = hw.read(30);
            self.regs.c[15] = hw.read(31);
        }
    }
}
