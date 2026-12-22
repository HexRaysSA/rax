//! Typed PC ownership. Aliases retain the target VM's Arc identities.
use super::COM1_IRQ;
use crate::snapshot::{CheckpointResource, PreparedResources, ResourceKey};
use rax_core::error::{Error, Result};
use rax_devices::dma::Dma;
use rax_devices::firmware::fw_cfg::FwCfg;
use rax_devices::input::i8042::{AUX_IRQ, I8042, KEYBOARD_IRQ};
use rax_devices::interrupt::ioapic::{IoApic, IoApicCheckpoint, PreparedIoApicCheckpoint};
use rax_devices::soc::sysctl::{
    PreparedSystemControlCheckpoint, SystemControl, SystemControlCheckpoint,
};
use rax_devices::storage::{fdc::Fdc, ide::IdeController};
use rax_devices::timer::hpet::Hpet;
use rax_devices::timer::rtc::{
    PreparedRtcCheckpoint, RTC_IRQ, RtcCheckpoint, RtcStub, RtcTimingCheckpoint,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

const LIMIT: usize = 60 * 1024 * 1024;
const TAG: &[u8; 8] = b"RAXPCD03";
const POWER_OFF_TAG: &[u8; 8] = b"RAXPCD04";
const PIC_INPUT_TAG: &[u8; 8] = b"RAXPCD05";
const CALENDAR_TAG: &[u8; 8] = b"RAXPCD02";
const LEGACY_TAG: &[u8; 8] = b"RAXPCD01";

/// Retained by the VMM, with the same handles registered in the PIO/MMIO buses.
#[derive(Clone)]
pub struct PcDevices {
    pub(super) powered_off: Arc<AtomicBool>,
    pub(crate) rtc: Arc<Mutex<RtcStub>>,
    pub(crate) fw_cfg: Arc<Mutex<FwCfg>>,
    pub(crate) ioapic: Arc<Mutex<IoApic>>,
    pub(crate) dma: Arc<Mutex<Dma>>,
    pub(crate) sysctl: Arc<Mutex<SystemControl>>,
    pub(crate) i8042: Arc<Mutex<I8042>>,
    pub(crate) ide_primary: Arc<Mutex<IdeController>>,
    pub(crate) ide_secondary: Arc<Mutex<IdeController>>,
    pub(crate) fdc: Arc<Mutex<Fdc>>,
    pub(crate) hpet: Arc<Mutex<Hpet>>,
}

/// Versioned private control image. Large immutable CDs live in the resource table.
/// Owned mutable bytes bind from immutable resource images before publication.
#[derive(Clone)]
pub(crate) struct PcCheckpoint {
    data: Vec<u8>,
    legacy_calendar: bool,
    powered_off: bool,
    rtc_timing: Option<RtcTimingCheckpoint>,
    software_pic_inputs: Option<[u8; 2]>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct State {
    rtc: RtcCheckpoint,
    fw_cfg: FwCfg,
    ioapic: IoApicCheckpoint,
    dma: Dma,
    sysctl: SystemControlCheckpoint,
    i8042: I8042,
    ide_primary: IdeController,
    ide_secondary: IdeController,
    fdc: Fdc,
    cds: [Option<ResourceKey>; 2],
    // Primary disk/PIO/ATAPI, secondary disk/PIO/ATAPI, then floppy media.
    buffers: [ResourceKey; 7],
}

pub(crate) struct PreparedPcCheckpoint {
    legacy_calendar: bool,
    powered_off: bool,
    rtc: PreparedRtcCheckpoint,
    rtc_timing: Option<RtcTimingCheckpoint>,
    software_pic_inputs: Option<[u8; 2]>,
    ioapic: PreparedIoApicCheckpoint,
    sysctl: PreparedSystemControlCheckpoint,
    state: State,
}

impl PreparedPcCheckpoint {
    pub(crate) fn software_pic_inputs(&self, native_irqchip: bool) -> Result<Option<[u8; 2]>> {
        if native_irqchip && self.software_pic_inputs.is_some() {
            return Err(invalid(
                "software PIC inputs require a software interrupt controller",
            ));
        }
        Ok(self.software_pic_inputs.map(|[master, slave]| {
            // Older PIC initialization could drop a held input. Rebind the
            // proven source levels without changing IRR or ISR.
            let com1 = u8::from(self.ioapic.line_asserted(COM1_IRQ)) << COM1_IRQ;
            let mut inputs = [master | com1, slave | u8::from(self.rtc.irq_asserted())];
            if let Some(irq) = self.state.i8042.output_irq() {
                inputs[usize::from(irq / 8)] |= 1 << (irq % 8);
            }
            inputs
        }))
    }

    pub(crate) fn speaker_gate(&self) -> bool {
        self.sysctl.speaker_gate()
    }

    pub(crate) fn irq_input_level(&self, irq: u8) -> bool {
        self.ioapic.line_asserted(irq)
    }

    pub(crate) fn recover_legacy_i8042_inputs(&mut self) -> Result<[(u8, bool); 2]> {
        let levels = i8042_irq_levels(&self.state.i8042);
        for (irq, asserted) in levels {
            self.ioapic.rebind_input(irq, asserted)?;
        }
        Ok(levels)
    }

    pub(crate) fn rtc_irq_level(&self, uses_native_irqchip: bool) -> Result<Option<bool>> {
        let level = self.rtc_timing.as_ref().map(|_| self.rtc.irq_asserted());
        if !uses_native_irqchip
            && let Some(level) = level
            && self.ioapic.line_asserted(RTC_IRQ) != level
        {
            return Err(invalid("I/O APIC RTC line differs from Register C"));
        }
        Ok(level)
    }
}

fn i8042_irq_levels(controller: &I8042) -> [(u8, bool); 2] {
    let output = controller.output_irq();
    [KEYBOARD_IRQ, AUX_IRQ].map(|irq| (irq, output == Some(irq)))
}

fn invalid(e: impl std::fmt::Display) -> Error {
    Error::InvalidConfig(format!("PC checkpoint: {e}"))
}
fn lock<T>(device: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    device.lock().map_err(|_| invalid("device lock poisoned"))
}

struct Held<'a> {
    rtc: MutexGuard<'a, RtcStub>,
    fw_cfg: MutexGuard<'a, FwCfg>,
    ioapic: MutexGuard<'a, IoApic>,
    dma: MutexGuard<'a, Dma>,
    sysctl: MutexGuard<'a, SystemControl>,
    i8042: MutexGuard<'a, I8042>,
    ide_primary: MutexGuard<'a, IdeController>,
    ide_secondary: MutexGuard<'a, IdeController>,
    fdc: MutexGuard<'a, Fdc>,
}
impl PcDevices {
    pub(crate) fn powered_off(&self) -> bool {
        self.powered_off.load(Ordering::Acquire)
    }

    // The VMM owns CPU dispatch and can also accept S5 while settling stopped I/O.
    pub(crate) fn set_powered_off(&self, powered_off: bool) {
        self.powered_off.store(powered_off, Ordering::Release);
    }

    fn hold(&self) -> Result<Held<'_>> {
        // PCI -> PC inventory order below -> shared ARM -> legacy -> GIC -> RAM.
        // Bus transactions acquire one of these locks and invoke no callbacks.
        Ok(Held {
            rtc: lock(&self.rtc)?,
            fw_cfg: lock(&self.fw_cfg)?,
            ioapic: lock(&self.ioapic)?,
            dma: lock(&self.dma)?,
            sysctl: lock(&self.sysctl)?,
            i8042: lock(&self.i8042)?,
            ide_primary: lock(&self.ide_primary)?,
            ide_secondary: lock(&self.ide_secondary)?,
            fdc: lock(&self.fdc)?,
        })
    }
    pub(crate) fn checkpoint_with<T>(
        &self,
        capture: impl FnOnce(PcCheckpoint, Vec<CheckpointResource>) -> Result<T>,
    ) -> Result<T> {
        let held = self.hold()?;
        let mut resources = Vec::new();
        let mut cds = [None; 2];
        for (slot, ide) in cds
            .iter_mut()
            .zip([&*held.ide_primary, &*held.ide_secondary])
        {
            if let Some(cd) = ide.checkpoint_cdrom() {
                let resource = CheckpointResource::boot_cdrom(cd)?;
                *slot = Some(resource.key());
                resources.push(resource);
            }
        }
        let mut primary = held.ide_primary.clone();
        let mut secondary = held.ide_secondary.clone();
        let mut fdc = held.fdc.clone();
        let [pd, pb, pa] = primary.take_checkpoint_buffers();
        let [sd, sb, sa] = secondary.take_checkpoint_buffers();
        let mut keys = Vec::with_capacity(7);
        for bytes in [pd, pb, pa, sd, sb, sa, fdc.take_checkpoint_image()] {
            let resource = CheckpointResource::pc_device_bytes(bytes)?;
            keys.push(resource.key());
            resources.push(resource);
        }
        let buffers: [ResourceKey; 7] = keys.try_into().map_err(|_| invalid("buffer inventory"))?;
        let state = State {
            rtc: held.rtc.checkpoint_state(),
            fw_cfg: held.fw_cfg.clone(),
            ioapic: held.ioapic.checkpoint_state()?,
            dma: held.dma.clone(),
            sysctl: held.sysctl.checkpoint_state(),
            i8042: held.i8042.clone(),
            ide_primary: primary,
            ide_secondary: secondary,
            fdc,
            cds,
            buffers,
        };
        state.validate(None, None)?;
        let data = rax_core::codec::serialize_limited(&state, LIMIT).map_err(invalid)?;
        let result = capture(
            PcCheckpoint {
                data,
                legacy_calendar: false,
                powered_off: self.powered_off(),
                rtc_timing: Some(held.rtc.timing_checkpoint()),
                software_pic_inputs: None,
            },
            resources,
        );
        drop(held);
        result
    }
    pub(crate) fn restore_with<T>(
        &self,
        prepared: PreparedPcCheckpoint,
        publish: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let mut held = self.hold()?;
        if prepared.legacy_calendar && held.rtc.uses_retired_calendar() {
            return Err(invalid("legacy PC calendar requires Wall mode"));
        }
        let result = publish()?;
        // Admission, allocation and all fallible guest/backend work have finished.
        prepared.rtc.commit(&mut held.rtc);
        held.rtc.restore_timing(prepared.rtc_timing);
        prepared.ioapic.commit(&mut held.ioapic);
        prepared.sysctl.commit(&mut held.sysctl);
        *held.fw_cfg = prepared.state.fw_cfg;
        *held.dma = prepared.state.dma;
        *held.i8042 = prepared.state.i8042;
        *held.ide_primary = prepared.state.ide_primary;
        *held.ide_secondary = prepared.state.ide_secondary;
        *held.fdc = prepared.state.fdc;
        self.set_powered_off(prepared.powered_off);
        Ok(result)
    }
}
impl State {
    fn buffer_sizes(&self) -> Result<[usize; 7]> {
        let mut sizes = [0; 7];
        for (size, key) in sizes.iter_mut().zip(self.buffers) {
            key.validate()?;
            if key.kind() != crate::snapshot::PC_DEVICE_BYTES_RESOURCE {
                return Err(invalid("wrong mutable buffer resource kind"));
            }
            *size = usize::try_from(key.size()).map_err(invalid)?;
        }
        Ok(sizes)
    }
    fn validate(
        &self,
        software_pic_inputs: Option<[u8; 2]>,
        com1_asserted: Option<bool>,
    ) -> Result<()> {
        let rtc = self.rtc.prepare()?;
        let ioapic = self.ioapic.prepare()?;
        self.i8042.validate_checkpoint()?;
        if let Some([master, slave]) = software_pic_inputs {
            // A previous PIC initialization could clear its IRQ8 input
            // cache while the source stayed high. It could never set it.
            let pic_rtc_line = slave & 1 != 0;
            let rtc_line = rtc.irq_asserted();
            if pic_rtc_line && !rtc_line {
                return Err(invalid("PIC RTC line differs from Register C"));
            }
            if ioapic.line_asserted(RTC_IRQ) != rtc_line {
                return Err(invalid("I/O APIC RTC line differs from Register C"));
            }
            if let Some(com1) = com1_asserted {
                if ioapic.line_asserted(COM1_IRQ) != com1 {
                    return Err(invalid("I/O APIC COM1 line differs from UART output"));
                }
                if master & (1 << COM1_IRQ) != 0 && !com1 {
                    return Err(invalid("PIC COM1 line differs from UART output"));
                }
            }
            for (irq, asserted) in i8042_irq_levels(&self.i8042) {
                if ioapic.line_asserted(irq) != asserted {
                    return Err(invalid(format!(
                        "I/O APIC i8042 IRQ{irq} line differs from output latch"
                    )));
                }
                let bank = [master, slave][usize::from(irq / 8)];
                if bank & (1 << (irq % 8)) != 0 && !asserted {
                    return Err(invalid(format!(
                        "PIC i8042 IRQ{irq} line differs from output latch"
                    )));
                }
            }
        }
        self.sysctl.prepare()?;
        self.fw_cfg.validate_checkpoint()?;
        self.dma.validate_checkpoint()?;
        let sizes = self.buffer_sizes()?;
        self.fdc.validate_checkpoint(sizes[6])?;
        for (index, ((ide, key), (cmd, ctrl))) in [&self.ide_primary, &self.ide_secondary]
            .into_iter()
            .zip(self.cds)
            .zip([(0x1f0, 0x3f6), (0x170, 0x376)])
            .enumerate()
        {
            let size = key
                .map(|key| {
                    key.validate()?;
                    if key.kind() != crate::snapshot::BOOT_CDROM_RESOURCE {
                        return Err(invalid("wrong CD resource kind"));
                    }
                    usize::try_from(key.size()).map_err(invalid)
                })
                .transpose()?;
            ide.validate_checkpoint(
                cmd,
                ctrl,
                size,
                sizes[index * 3..index * 3 + 3].try_into().unwrap(),
            )?;
        }
        Ok(())
    }
}
impl PcCheckpoint {
    pub(crate) fn with_software_pic_inputs(mut self, inputs: [u8; 2]) -> Self {
        self.software_pic_inputs = Some(inputs);
        self
    }

    fn state(&self) -> Result<State> {
        self.state_with_com1(None)
    }

    fn state_with_com1(&self, com1_asserted: Option<bool>) -> Result<State> {
        if self.data.is_empty() || self.data.len() > LIMIT {
            return Err(invalid("control image length"));
        }
        if self.powered_off && self.rtc_timing.is_none() {
            return Err(invalid("S5 requires RTC timing"));
        }
        if self.software_pic_inputs.is_some() && self.rtc_timing.is_none() {
            return Err(invalid("software PIC inputs require RTC timing"));
        }
        let state: State =
            rax_core::codec::deserialize_limited::<_, LIMIT>(&self.data).map_err(invalid)?;
        if let Some(timing) = &self.rtc_timing {
            timing.validate()?;
            state.rtc.validate_irq_summary()?;
        }
        state.validate(self.software_pic_inputs, com1_asserted)?;
        Ok(state)
    }
    pub(crate) fn validate(&self) -> Result<()> {
        self.state().map(|_| ())
    }
    pub(crate) fn validate_com1(&self, asserted: bool) -> Result<()> {
        self.state_with_com1(Some(asserted)).map(|_| ())
    }
    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn i8042_irq_levels(&self) -> Result<[(u8, bool); 2]> {
        Ok(i8042_irq_levels(&self.state()?.i8042))
    }
    pub(crate) fn references(&self) -> Result<Vec<ResourceKey>> {
        let state = self.state()?;
        Ok(state
            .cds
            .into_iter()
            .flatten()
            .chain(state.buffers)
            .collect())
    }
    pub(crate) fn admit_calendar(&self, retired: bool) -> Result<()> {
        if self.legacy_calendar && retired {
            return Err(invalid("legacy PC calendar requires Wall mode"));
        }
        Ok(())
    }
    pub(crate) fn encoded(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut bytes = match &self.rtc_timing {
            Some(timing) => {
                let mut bytes = match self.software_pic_inputs {
                    Some(inputs) => {
                        let mut bytes = PIC_INPUT_TAG.to_vec();
                        bytes.push(u8::from(self.powered_off));
                        bytes.extend_from_slice(&inputs);
                        bytes
                    }
                    None if self.powered_off => POWER_OFF_TAG.to_vec(),
                    None => TAG.to_vec(),
                };
                bytes.extend_from_slice(&rax_core::codec::serialize(timing).map_err(invalid)?);
                bytes
            }
            None if self.legacy_calendar => LEGACY_TAG.to_vec(),
            None => CALENDAR_TAG.to_vec(),
        };
        bytes.extend_from_slice(&self.data);
        Ok(bytes)
    }
    pub(crate) fn decode(raw: &[u8]) -> Result<Self> {
        let (tag, body) = raw
            .split_first_chunk::<8>()
            .ok_or_else(|| invalid("unsupported control tag"))?;
        let (powered_off, software_pic_inputs, body) = if tag == PIC_INPUT_TAG {
            let (&[powered_off, master, slave], body) = body
                .split_first_chunk::<3>()
                .ok_or_else(|| invalid("truncated power flag and software PIC inputs"))?;
            let powered_off = match powered_off {
                0 => false,
                1 => true,
                _ => return Err(invalid("invalid S5 power flag")),
            };
            (powered_off, Some([master, slave]), body)
        } else {
            (tag == POWER_OFF_TAG, None, body)
        };
        let (legacy_calendar, rtc_timing, data) = match tag {
            TAG | POWER_OFF_TAG | PIC_INPUT_TAG => {
                let (timing, data) = body
                    .split_at_checked(RtcTimingCheckpoint::WIRE_SIZE)
                    .ok_or_else(|| invalid("truncated RTC timing"))?;
                let timing = rax_core::codec::deserialize_strict(timing).map_err(invalid)?;
                (false, Some(timing), data)
            }
            CALENDAR_TAG => (false, None, body),
            LEGACY_TAG => (true, None, body),
            _ => return Err(invalid("unsupported control tag")),
        };
        if data.len() > LIMIT {
            return Err(invalid("control image length"));
        }
        let image = Self {
            data: data.to_vec(),
            legacy_calendar,
            powered_off,
            rtc_timing,
            software_pic_inputs,
        };
        image.validate()?;
        Ok(image)
    }
    pub(crate) fn prepare(&self, resources: &PreparedResources) -> Result<PreparedPcCheckpoint> {
        let mut state = self.state()?;
        for (ide, key) in [&mut state.ide_primary, &mut state.ide_secondary]
            .into_iter()
            .zip(state.cds)
        {
            ide.bind_checkpoint_cdrom(key.map(|key| resources.resolve(key)).transpose()?);
        }
        let copy = |key| -> Result<Vec<u8>> {
            let source = resources.resolve(key)?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(source.len()).map_err(invalid)?;
            bytes.extend_from_slice(&source);
            Ok(bytes)
        };
        let keys = state.buffers;
        state
            .ide_primary
            .bind_checkpoint_buffers([copy(keys[0])?, copy(keys[1])?, copy(keys[2])?]);
        state.ide_secondary.bind_checkpoint_buffers([
            copy(keys[3])?,
            copy(keys[4])?,
            copy(keys[5])?,
        ]);
        state.fdc.bind_checkpoint_image(copy(keys[6])?);
        Ok(PreparedPcCheckpoint {
            legacy_calendar: self.legacy_calendar,
            powered_off: self.powered_off,
            rtc: state.rtc.prepare()?,
            rtc_timing: self.rtc_timing.clone(),
            software_pic_inputs: self.software_pic_inputs,
            ioapic: state.ioapic.prepare()?,
            sysctl: state.sysctl.prepare()?,
            state,
        })
    }
}

#[cfg(all(test, feature = "guest-x86_64"))]
mod tests;
