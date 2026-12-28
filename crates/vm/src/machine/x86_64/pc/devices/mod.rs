//! Typed PC ownership. Aliases retain the target VM's Arc identities.
use super::COM1_IRQ;
use crate::snapshot::{CheckpointResource, PreparedResources, ResourceKey};
use rax_core::error::{Error, Result};
use rax_devices::display::vga::{Vga, VgaCheckpoint};
use rax_devices::dma::Dma;
use rax_devices::firmware::fw_cfg::FwCfg;
use rax_devices::input::i8042::{AUX_IRQ, I8042, KEYBOARD_IRQ};
use rax_devices::interrupt::ioapic::{IoApic, IoApicCheckpoint, PreparedIoApicCheckpoint};
use rax_devices::pc_firmware::{MAX_BIOS_ROM_BYTES, MIN_BIOS_ROM_BYTES, PcFirmwareMap};
use rax_devices::power::pm::{Piix4Pm, Piix4PmCheckpoint};
use rax_devices::serial::debug::{self, DebugPort};
use rax_devices::soc::sysctl::{
    PreparedSystemControlCheckpoint, SystemControl, SystemControlCheckpoint,
};
use rax_devices::storage::{
    fdc::Fdc,
    ide::{BmdmaChannelState, IdeController, Piix3IdeBmdma},
};
use rax_devices::timer::hpet::{Hpet, HpetCheckpoint};
use rax_devices::timer::rtc::{
    PreparedRtcCheckpoint, RTC_IRQ, RtcCheckpoint, RtcStub, RtcTimingCheckpoint,
};
use rax_memory::reservations::DeviceMemory;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

const LIMIT: usize = 60 * 1024 * 1024;
const TAG: &[u8; 8] = b"RAXPCD03";
const POWER_OFF_TAG: &[u8; 8] = b"RAXPCD04";
const PIC_INPUT_TAG: &[u8; 8] = b"RAXPCD05";
const FIRMWARE_TAG: &[u8; 8] = b"RAXPCD06";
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
    pub(crate) debugcon: Arc<Mutex<DebugPort>>,
    pub(crate) debugcon_port: u16,
    pub(crate) firmware: Option<Arc<PcFirmwareMap>>,
    /// Latched platform reset request: 0 = none, 1 = warm CPU reset, 2 = hard reset.
    pub(crate) pending_reset: Arc<AtomicU8>,
    /// Packed `00:01.0` PIIX3 `PIRQRC[A..D]` (`0x60..=0x63`) register mirror.
    pub(crate) pirq_routes: Arc<AtomicU32>,
    /// QEMU/Bochs StdVGA (`00:02.0`), attached in real-firmware (`--bios`) mode.
    pub(crate) stdvga: Option<Arc<Mutex<Vga>>>,
    /// Optional VGA Expansion ROM bytes for self-contained firmware checkpoints.
    pub(crate) vga_rom: Option<Arc<Vec<u8>>>,
    /// PIIX3 IDE Bus Master DMA (`00:01.1` BAR4), attached in real-firmware mode.
    pub(crate) ide_bmdma: Option<Arc<Mutex<Piix3IdeBmdma<DeviceMemory>>>>,
    /// PIIX4 ACPI Power Management (`00:01.3` PMBA + `0xB2`/`0xB3`), attached in real-firmware mode.
    pub(crate) piix4_pm: Option<Arc<Mutex<Piix4Pm>>>,
}

/// Extended real-firmware PC (`--bios`) state stored in `RAXPCD06`.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct FirmwareExt {
    pam_raw: u32,
    a20_enabled: bool,
    pirq_routes: u32,
    pic_elcr: [u8; 2],
    hpet: HpetCheckpoint,
    piix4_pm: Option<Piix4PmCheckpoint>,
    ide_bmdma: Option<[BmdmaChannelState; 2]>,
    vga: Option<VgaCheckpoint>,
    vga_vram: Option<ResourceKey>,
    bios_rom: ResourceKey,
    vga_rom: Option<ResourceKey>,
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
    firmware_ext: Option<FirmwareExt>,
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

struct PreparedFirmwareExt {
    pam_raw: u32,
    a20_enabled: bool,
    pirq_routes: u32,
    pic_elcr: [u8; 2],
    hpet: HpetCheckpoint,
    piix4_pm: Option<Piix4PmCheckpoint>,
    ide_bmdma: Option<[BmdmaChannelState; 2]>,
    vga: Option<(VgaCheckpoint, Vec<u8>)>,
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
    firmware: Option<PreparedFirmwareExt>,
}

impl PreparedPcCheckpoint {
    pub(crate) fn software_pic_elcr(&self) -> Option<[u8; 2]> {
        self.firmware.as_ref().map(|fw| fw.pic_elcr)
    }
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

    pub(crate) fn attach_firmware(&mut self, firmware: Arc<PcFirmwareMap>) {
        self.firmware = Some(firmware);
    }

    pub(crate) fn configure_debugcon(&mut self, port: u16, file: Option<std::fs::File>) {
        self.debugcon_port = port;
        if let Some(file) = file {
            if let Ok(mut guard) = self.debugcon.lock() {
                *guard = DebugPort::with_file(file);
            }
        }
    }

    pub(crate) fn debugcon_port(&self) -> u16 {
        self.debugcon_port
    }

    pub(crate) fn default_debugcon_port() -> u16 {
        debug::PORT_BASE
    }

    pub(crate) fn request_reset(&self, hard: bool) {
        let code = if hard { 2 } else { 1 };
        let _ = self
            .pending_reset
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.max(code))
            });
    }

    pub(crate) fn has_pending_reset(&self) -> bool {
        self.pending_reset.load(Ordering::Acquire) != 0
    }

    pub(crate) fn take_pending_reset(&self) -> Option<bool> {
        match self.pending_reset.swap(0, Ordering::AcqRel) {
            0 => None,
            1 => Some(false),
            _ => Some(true),
        }
    }

    pub(crate) fn flush_outputs(&self) {
        if let Ok(mut ide) = self.ide_primary.lock() {
            let _ = ide.flush();
        }
        if let Ok(mut ide) = self.ide_secondary.lock() {
            let _ = ide.flush();
        }
        if let Ok(mut dbg) = self.debugcon.lock() {
            let _ = dbg.flush();
        }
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
        let firmware_ext = if let Some(ref fw) = self.firmware {
            let hpet = lock(&self.hpet)?.checkpoint_state();
            let piix4_pm = self
                .piix4_pm
                .as_ref()
                .map(|pm| Ok::<_, Error>(lock(pm)?.checkpoint_state()))
                .transpose()?;
            let ide_bmdma = self
                .ide_bmdma
                .as_ref()
                .map(|bm| Ok::<_, Error>(lock(bm)?.checkpoint_state()))
                .transpose()?;
            let (vga, vga_vram) = if let Some(ref vga_lock) = self.stdvga {
                let vga_guard = lock(vga_lock)?;
                let ckpt = vga_guard.checkpoint_state();
                let vram_res = CheckpointResource::pc_device_bytes(vga_guard.vram().to_vec())?;
                let vram_key = vram_res.key();
                resources.push(vram_res);
                (Some(ckpt), Some(vram_key))
            } else {
                (None, None)
            };
            let bios_res = CheckpointResource::pc_device_bytes(fw.bios_rom().as_ref().clone())?;
            let bios_rom = bios_res.key();
            resources.push(bios_res);
            let vga_rom = if let Some(ref rom) = self.vga_rom {
                let rom_res = CheckpointResource::pc_device_bytes(rom.as_ref().clone())?;
                let key = rom_res.key();
                resources.push(rom_res);
                Some(key)
            } else {
                None
            };
            Some(FirmwareExt {
                pam_raw: fw.pam_raw(),
                a20_enabled: fw.a20_enabled(),
                pirq_routes: self.pirq_routes.load(Ordering::Acquire),
                pic_elcr: [0, 0],
                hpet,
                piix4_pm,
                ide_bmdma,
                vga,
                vga_vram,
                bios_rom,
                vga_rom,
            })
        } else {
            None
        };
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
                firmware_ext,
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
        if self.firmware.is_some() != prepared.firmware.is_some() {
            return Err(invalid("PC firmware checkpoint topology mismatch"));
        }
        let mut hpet_guard = if prepared.firmware.is_some() {
            Some(lock(&self.hpet)?)
        } else {
            None
        };
        let mut pm_guard = self.piix4_pm.as_ref().map(|pm| lock(pm)).transpose()?;
        let mut bm_guard = self.ide_bmdma.as_ref().map(|bm| lock(bm)).transpose()?;
        let mut vga_guard = self.stdvga.as_ref().map(|vga| lock(vga)).transpose()?;
        if let Some(ref fw) = prepared.firmware {
            if fw.piix4_pm.is_some() != pm_guard.is_some()
                || fw.ide_bmdma.is_some() != bm_guard.is_some()
                || fw.vga.is_some() != vga_guard.is_some()
            {
                return Err(invalid("PC firmware device set mismatch"));
            }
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
        if let Some(fw) = prepared.firmware {
            if let Some(ref mut hpet) = hpet_guard {
                hpet.restore_checkpoint_state(fw.hpet);
            }
            if let (Some(pm), Some(ckpt)) = (pm_guard.as_mut(), fw.piix4_pm) {
                pm.restore_checkpoint_state(ckpt);
            }
            if let (Some(bm), Some(channels)) = (bm_guard.as_mut(), fw.ide_bmdma) {
                bm.restore_state(channels);
            }
            if let (Some(vga), Some((ckpt, vram))) = (vga_guard.as_mut(), fw.vga) {
                vga.restore_checkpoint_state(ckpt, vram).map_err(invalid)?;
            }
            if let Some(ref map) = self.firmware {
                map.restore_pam_raw(fw.pam_raw);
                map.set_a20(fw.a20_enabled);
            }
            self.pirq_routes.store(fw.pirq_routes, Ordering::Release);
        }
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

    pub(crate) fn with_software_pic_elcr(mut self, elcr: [u8; 2]) -> Self {
        if let Some(ref mut fw) = self.firmware_ext {
            fw.pic_elcr = elcr;
        }
        self
    }

    /// Resolve stored BIOS and optional VGA BIOS ROM bytes from prepared
    /// checkpoint resources for self-contained firmware resume.
    pub(crate) fn firmware_roms(
        &self,
        resources: &PreparedResources,
    ) -> Result<Option<(Arc<Vec<u8>>, Option<Arc<Vec<u8>>>)>> {
        let Some(ref fw) = self.firmware_ext else {
            return Ok(None);
        };
        let bios = resources.resolve(fw.bios_rom)?;
        if !bios.len().is_power_of_two()
            || !(MIN_BIOS_ROM_BYTES..=MAX_BIOS_ROM_BYTES).contains(&bios.len())
        {
            return Err(invalid("invalid firmware BIOS ROM resource size"));
        }
        let vga = fw
            .vga_rom
            .map(|key| -> Result<Arc<Vec<u8>>> {
                let rom = resources.resolve(key)?;
                if rom.is_empty() || rom.len() > 512 * 1024 {
                    return Err(invalid("invalid firmware VGA BIOS ROM resource size"));
                }
                Ok(rom)
            })
            .transpose()?;
        Ok(Some((bios, vga)))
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
        let mut keys: Vec<ResourceKey> = state
            .cds
            .into_iter()
            .flatten()
            .chain(state.buffers)
            .collect();
        if let Some(ref fw) = self.firmware_ext {
            keys.push(fw.bios_rom);
            if let Some(key) = fw.vga_rom {
                keys.push(key);
            }
            if let Some(key) = fw.vga_vram {
                keys.push(key);
            }
        }
        Ok(keys)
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
                let mut bytes = if let Some(ref fw) = self.firmware_ext {
                    let inputs = self.software_pic_inputs.ok_or_else(|| {
                        invalid("firmware PC checkpoint requires software PIC inputs")
                    })?;
                    let fw_bytes =
                        rax_core::codec::serialize_limited(fw, LIMIT).map_err(invalid)?;
                    let fw_len = u32::try_from(fw_bytes.len())
                        .map_err(|_| invalid("firmware extension size overflow"))?;
                    let mut bytes = FIRMWARE_TAG.to_vec();
                    bytes.push(u8::from(self.powered_off));
                    bytes.extend_from_slice(&inputs);
                    bytes.extend_from_slice(&rax_core::codec::serialize(timing).map_err(invalid)?);
                    bytes.extend_from_slice(&fw_len.to_le_bytes());
                    bytes.extend_from_slice(&fw_bytes);
                    bytes.extend_from_slice(&self.data);
                    return Ok(bytes);
                } else {
                    match self.software_pic_inputs {
                        Some(inputs) => {
                            let mut bytes = PIC_INPUT_TAG.to_vec();
                            bytes.push(u8::from(self.powered_off));
                            bytes.extend_from_slice(&inputs);
                            bytes
                        }
                        None if self.powered_off => POWER_OFF_TAG.to_vec(),
                        None => TAG.to_vec(),
                    }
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
        let (powered_off, software_pic_inputs, body) =
            if tag == PIC_INPUT_TAG || tag == FIRMWARE_TAG {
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
        let (legacy_calendar, rtc_timing, firmware_ext, data) = match tag {
            FIRMWARE_TAG => {
                let (timing, rest) = body
                    .split_at_checked(RtcTimingCheckpoint::WIRE_SIZE)
                    .ok_or_else(|| invalid("truncated RTC timing"))?;
                let timing = rax_core::codec::deserialize_strict(timing).map_err(invalid)?;
                let (len_bytes, rest) = rest
                    .split_first_chunk::<4>()
                    .ok_or_else(|| invalid("truncated firmware extension length"))?;
                let fw_len = u32::from_le_bytes(*len_bytes) as usize;
                let (fw_raw, data) = rest
                    .split_at_checked(fw_len)
                    .ok_or_else(|| invalid("truncated firmware extension payload"))?;
                let fw: FirmwareExt =
                    rax_core::codec::deserialize_limited::<_, LIMIT>(fw_raw).map_err(invalid)?;
                (false, Some(timing), Some(fw), data)
            }
            TAG | POWER_OFF_TAG | PIC_INPUT_TAG => {
                let (timing, data) = body
                    .split_at_checked(RtcTimingCheckpoint::WIRE_SIZE)
                    .ok_or_else(|| invalid("truncated RTC timing"))?;
                let timing = rax_core::codec::deserialize_strict(timing).map_err(invalid)?;
                (false, Some(timing), None, data)
            }
            CALENDAR_TAG => (false, None, None, body),
            LEGACY_TAG => (true, None, None, body),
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
            firmware_ext,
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
        let firmware = if let Some(ref fw) = self.firmware_ext {
            let _ = self.firmware_roms(resources)?;
            let vga = match (&fw.vga, fw.vga_vram) {
                (Some(ckpt), Some(vram_key)) => {
                    let vram = copy(vram_key)?;
                    let mut probe = Vga::new_stdvga();
                    probe
                        .restore_checkpoint_state(ckpt.clone(), vram.clone())
                        .map_err(invalid)?;
                    Some((ckpt.clone(), vram))
                }
                (None, None) => None,
                _ => return Err(invalid("inconsistent StdVGA checkpoint state and VRAM key")),
            };
            Some(PreparedFirmwareExt {
                pam_raw: fw.pam_raw,
                a20_enabled: fw.a20_enabled,
                pirq_routes: fw.pirq_routes,
                pic_elcr: fw.pic_elcr,
                hpet: fw.hpet.clone(),
                piix4_pm: fw.piix4_pm.clone(),
                ide_bmdma: fw.ide_bmdma,
                vga,
            })
        } else {
            None
        };
        Ok(PreparedPcCheckpoint {
            legacy_calendar: self.legacy_calendar,
            powered_off: self.powered_off,
            rtc: state.rtc.prepare()?,
            rtc_timing: self.rtc_timing.clone(),
            software_pic_inputs: self.software_pic_inputs,
            ioapic: state.ioapic.prepare()?,
            sysctl: state.sysctl.prepare()?,
            state,
            firmware,
        })
    }
}

#[cfg(all(test, feature = "guest-x86_64"))]
mod tests;
