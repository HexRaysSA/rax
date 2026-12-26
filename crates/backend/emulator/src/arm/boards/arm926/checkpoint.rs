//! Tagged ARM926 board records and their admission checks.
use super::*;
use rax_isa_arm::aarch32::adapter::context::validate_cpu;
use rax_isa_arm::aarch32::system::dcc::Dcc;

impl Arm926BoardVcpu {
    pub fn save_board_context(&self) -> Result<Vec<u8>> {
        let profile = self.cpu.core_profile();
        let payload = BoardCheckpointPayload {
            id: self.id,
            isa: profile.isa,
            has_vfp9_s: profile.has_vfp(),
            cpu: self.cpu.clone(),
            tcm: self.cpu.tcm.clone(),
            jazelle: self.cpu.jazelle,
            psr_j_bits: self.cpu.psr_j_bits(),
            xscale: self.cpu.xscale,
            insn_count: self.insn_count,
            devices: if let Some(platform) = &self.bridge.platform {
                BoardPeripherals::Platform {
                    identity: platform.factory.identity().to_owned(),
                    state: platform.devices.save()?,
                }
            } else {
                self.bridge.inner.borrow().devices.clone()
            },
        };
        let extended = self.bridge.platform.is_some()
            || self.cpu.dcc.status() != 0
            || self.cpu.tlb_lockdown != 0;
        let encoded = if extended {
            codec::serialize_limited(
                &(payload, self.cpu.dcc, self.cpu.tlb_lockdown),
                MAX_BOARD_CONTEXT,
            )
        } else {
            codec::serialize_limited(&payload, MAX_BOARD_CONTEXT)
        }
        .map_err(|e| Error::Emulator(format!("ARM926 board checkpoint encode: {e}")))?;
        let tag = if extended {
            self.extended_tag()
        } else {
            self.context_tag()
        };
        let mut raw = Vec::with_capacity(tag.len() + encoded.len());
        raw.extend_from_slice(tag);
        raw.extend_from_slice(&encoded);
        Ok(raw)
    }

    fn extended_tag(&self) -> &'static [u8; 8] {
        if self.bridge.platform.is_some() {
            b"RAXSOC01"
        } else if self.board == Arm32BoardKind::IntegratorCp {
            b"RAXICP03"
        } else {
            b"RAXVPB03"
        }
    }

    pub(super) fn decode_board_payload(&self, raw: &[u8]) -> Result<BoardCheckpointPayload> {
        let tag = self.context_tag();
        let old_tag = match self.board {
            Arm32BoardKind::IntegratorCp => b"RAXICP01",
            _ => b"RAXVPB01",
        };
        let extended = raw.starts_with(self.extended_tag());
        let Some(body) = raw
            .strip_prefix(self.extended_tag())
            .or_else(|| raw.strip_prefix(tag))
            .or_else(|| {
                raw.strip_prefix(old_tag)
                    .filter(|_| self.bridge.platform.is_none())
            })
        else {
            return Err(Error::InvalidConfig(
                "ARM926 board checkpoint tag does not match target board".into(),
            ));
        };
        if body.len() > MAX_BOARD_CONTEXT {
            return Err(Error::InvalidConfig(
                "ARM926 board checkpoint exceeds budget".into(),
            ));
        }
        let mut payload: BoardCheckpointPayload = if extended {
            let (mut payload, dcc, lockdown): (BoardCheckpointPayload, Dcc, u32) =
                codec::deserialize_limited::<_, MAX_BOARD_CONTEXT>(body).map_err(|e| {
                    Error::Emulator(format!("ARM926 extended board checkpoint decode: {e}"))
                })?;
            if payload.isa != Aarch32Isa::V5TEJ
                || self.bridge.platform.is_some() && !payload.has_vfp9_s
            {
                return Err(Error::InvalidConfig(
                    "ARM926 checkpoint profile mismatch".into(),
                ));
            }
            payload.cpu.dcc = dcc;
            if lockdown & !0x1c00_0001 != 0 {
                return Err(Error::InvalidConfig(
                    "invalid ARM926 lockdown register".into(),
                ));
            }
            payload.cpu.tlb_lockdown = lockdown;
            payload
        } else {
            codec::deserialize_limited::<_, MAX_BOARD_CONTEXT>(body)
                .map_err(|e| Error::Emulator(format!("ARM926 board checkpoint decode: {e}")))?
        };
        payload
            .jazelle
            .validate_saved(payload.psr_j_bits, raw.starts_with(old_tag))
            .map_err(|message| Error::InvalidConfig(message.into()))?;
        if payload.id != self.id {
            return Err(Error::InvalidConfig(
                "ARM926 board checkpoint vCPU ID mismatch".into(),
            ));
        }
        match (&self.board, &payload.devices, &self.bridge.platform) {
            (Arm32BoardKind::IntegratorCp, BoardPeripherals::IntegratorCp(_), None)
            | (Arm32BoardKind::VersatilePb, BoardPeripherals::VersatilePb(_), None) => {}
            (_, BoardPeripherals::Platform { identity, .. }, Some(instance))
                if identity == instance.factory.identity() => {}
            _ => {
                return Err(Error::InvalidConfig(
                    "ARM926 board checkpoint peripheral set does not match target board".into(),
                ));
            }
        }
        if payload.isa == Aarch32Isa::V5TEJ {
            let prof = Aarch32CoreProfile::arm926ejs(payload.has_vfp9_s);
            payload.cpu.configured_fp_isa = Some(Aarch32Isa::V5TEJ);
            payload.cpu.configured_profile = Some(prof);
        } else {
            payload.cpu.configured_fp_isa = Some(payload.isa);
            payload.cpu.configured_profile = Some(Aarch32CoreProfile::for_isa(payload.isa));
        }
        payload.cpu.standalone_hstr = Some(0);
        payload.cpu.tcm = payload.tcm.clone();
        payload.cpu.jazelle = payload.jazelle;
        payload.cpu.restore_psr_j_bits(payload.psr_j_bits);
        payload.cpu.xscale = payload.xscale;
        validate_cpu(&payload.cpu)?;
        Ok(payload)
    }

    pub fn restore_board_context(&mut self, raw: &[u8]) -> Result<()> {
        let mut payload = self.decode_board_payload(raw)?;
        if let (Some(live), BoardPeripherals::Platform { state, .. }) =
            (&mut self.bridge.platform, &mut payload.devices)
        {
            *live = Instance::new(live.factory.clone(), self.bridge.mem.clone(), Some(state))?;
            *state = Vec::new();
        }
        self.cpu = payload.cpu;
        self.insn_count = payload.insn_count;
        self.excl = ExclusiveMonitor::default();
        self.bridge.inner.borrow_mut().devices = payload.devices;
        self.bridge.platform_lines.set(None);
        self.sync_bridge_from_cpu();
        self.native.forget_memory();
        Ok(())
    }
}
