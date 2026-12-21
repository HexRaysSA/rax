//! Experimental GT-B2710 handoff target. Expects a *loaded* flat AMSS image,
//! not a Samsung download package. Unsupported devices remain external aborts.
use super::arm926::platform::*;
use crate::config::{ArchKind, BackendKind, CliConfig, MemorySize, VmConfig};
use crate::devices::bus::{MmioBus, MmioDevice, MmioRange, SharedMmioDevice};
use crate::devices::onenand::{self, Medium, OneNand};
use crate::error::{Error, Result};
use crate::host::board::{Command, Host};
use crate::isa::arm::aarch32::dcc::Dcc;
use crate::vm::Vmm;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

mod gpio;
mod panel;
pub const RAM: u64 = 128 << 20;
const MAX_SAVED: usize = 524288;
// XEKC1 OSBL 0x034bb5a0 selects this window when bit 16 at 0x80028000 is clear.
pub const FLASH: u64 = 0x3800_0000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub image: PathBuf,
    pub sha256: String,
    pub load: u32,
    pub entry: u32,
}

pub struct Machine {
    image: Arc<[u8]>,
    path: PathBuf,
    manifest: Manifest,
    factory: Arc<Factory>,
}
impl Machine {
    pub fn open(manifest: &Path, media: Medium, host: Host) -> Result<Self> {
        let spec: Manifest = serde_json::from_slice(&std::fs::read(manifest)?)
            .map_err(|e| Error::InvalidConfig(e.to_string()))?;
        let path = manifest
            .parent()
            .unwrap_or(Path::new("."))
            .join(&spec.image);
        if path.metadata()?.len() > RAM {
            return Err(Error::KernelLoad("AMSS exceeds handset RAM".into()));
        }
        let image = std::fs::read(&path)?;
        if image.len() >= 1024
            && image[image.len() - 1024..].starts_with(&0xabcdabcdu32.to_le_bytes())
        {
            return Err(Error::KernelLoad(
                "Samsung download package needs preparation before handoff".into(),
            ));
        }
        let hash = format!("{:x}", Sha256::digest(&image));
        if spec.sha256 != hash {
            return Err(Error::KernelLoad("AMSS SHA-256 mismatch".into()));
        }
        let identity = format!("gt-b2710/5/{hash}/{:08x}/{:08x}", spec.load, spec.entry);
        Ok(Self {
            image: image.into(),
            path,
            manifest: spec,
            factory: Arc::new(Factory {
                identity,
                media,
                host,
            }),
        })
    }
    pub fn boot(&self) -> Result<Vmm> {
        let config = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::Armv5tej),
                backend: Some(BackendKind::Emulator),
                vcpus: Some(1),
                memory: Some(MemorySize(RAM)),
                kernel: Some(self.path.clone()),
                ..Default::default()
            },
            None,
        )?;
        let machine = Handoff {
            name: "gt-b2710",
            load: self.manifest.load,
            entry: self.manifest.entry,
            image: self.image.clone(),
        };
        Vmm::new_arm926(config, Box::new(machine), self.factory.clone())
    }
}

struct Factory {
    identity: String,
    media: Medium,
    host: Host,
}

#[derive(Default, Serialize, Deserialize)]
struct Inputs {
    keys: BTreeSet<u16>,
    battery_mv: Option<u16>,
    accessory: Option<String>,
    rx: VecDeque<u8>,
}
struct Platform {
    gpio: Arc<Mutex<gpio::Gpio>>,
    panel: Arc<Mutex<panel::Panel>>,
    interrupts: Arc<Mutex<Interrupts>>,
    flash: Arc<Mutex<OneNand>>,
    host: Host,
    inputs: Inputs,
}
#[derive(Serialize, Deserialize)]
struct Saved {
    gpio: gpio::Gpio,
    panel: panel::Panel,
    interrupts: Interrupts,
    flash: onenand::State,
    digest: [u8; 32],
    inputs: Inputs,
}

struct BootStrap;

// OKL4 XEKC1 0xf000e108 and 0xf000e234 split the two enable/clear
// banks at source 25. 0xf000e0a0 programs the trampoline priority word.
#[derive(Default, Serialize, Deserialize)]
struct Interrupts {
    enabled: [u32; 2],
    pending: [u32; 2],
    priority: u32,
    last_kick: u64,
    timer_control: u32,
    now: u64,
}
impl Interrupts {
    fn irq(&self) -> bool {
        self.pending
            .iter()
            .zip(self.enabled)
            .any(|(p, mask)| *p & mask != 0)
    }
}
impl MmioDevice for Interrupts {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if self.try_read(addr, data).is_err() {
            data.fill(0xff);
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        let _ = self.try_write(addr, data);
    }
    fn try_read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        if data.len() != 4 {
            return Err(Error::Emulator("expected word".into()));
        }
        let value = match addr {
            0x80006030 => self.enabled[0],
            0x80006034 => self.enabled[1],
            0x80006594 => self.priority,
            0x80010034 => self.timer_control,
            // Slow clock counter sampled twice at 0xf000e344.
            0x80034008 => ((u128::from(self.now) * 32768) / 1_000_000_000) as u32,
            _ => return Err(Error::Emulator("unmodeled QSC6270 register".into())),
        };
        data.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        let word = u32::from_le_bytes(
            data.try_into()
                .map_err(|_| Error::Emulator("expected word".into()))?,
        );
        match addr {
            0x80006000 => self.pending[0] &= !word,
            0x80006004 => self.pending[1] &= !word,
            0x80006030 => self.enabled[0] = word,
            0x80006034 => self.enabled[1] = word,
            0x80006594 => self.priority = word,
            0x80010034 => self.timer_control = word,
            0x8003400c if word & 1 != 0 => self.last_kick = self.now,
            _ => return Err(Error::Emulator("unmodeled QSC6270 register".into())),
        }
        Ok(())
    }
}
impl MmioDevice for BootStrap {
    fn read(&mut self, _: u64, data: &mut [u8]) {
        data.fill(0);
    }
    fn write(&mut self, _: u64, _: &[u8]) {}
    fn try_write(&mut self, _: u64, _: &[u8]) -> Result<()> {
        Err(Error::Emulator("read-only boot configuration".into()))
    }
}

impl PlatformFactory for Factory {
    fn identity(&self) -> &str {
        &self.identity
    }
    fn create(
        &self,
        _ram: DmaMemory,
        bus: &mut MmioBus,
        saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        let (state, inputs, digest, interrupts, panel, gpio) = if let Some(bytes) = saved {
            let mut saved: Saved = crate::codec::deserialize_limited::<_, MAX_SAVED>(bytes)
                .map_err(|e| Error::InvalidConfig(e.to_string()))?;
            saved.panel.prepare_restore()?;
            saved.gpio.validate()?;
            if saved.inputs.rx.len() > 65536
                || saved
                    .inputs
                    .accessory
                    .as_ref()
                    .is_some_and(|s| s.len() > 64)
            {
                return Err(Error::InvalidConfig(
                    "invalid handset input checkpoint".into(),
                ));
            }
            (
                saved.flash,
                saved.inputs,
                Some(saved.digest),
                saved.interrupts,
                saved.panel,
                saved.gpio,
            )
        } else {
            (
                Default::default(),
                Default::default(),
                None,
                Interrupts::default(),
                panel::Panel::default(),
                gpio::Gpio::default(),
            )
        };
        let gpio = Arc::new(Mutex::new(gpio));
        for base in gpio::BASES {
            bus.register(
                MmioRange { base, len: 0x2c },
                Box::new(SharedMmioDevice::new(gpio.clone())),
            )?;
        }
        let panel = Arc::new(Mutex::new(panel));
        for base in [panel::COMMAND, panel::DATA] {
            bus.register(
                MmioRange { base, len: 2 },
                Box::new(SharedMmioDevice::new(panel.clone())),
            )?;
        }
        let interrupts = Arc::new(Mutex::new(interrupts));
        for (base, len) in [(0x80006000, 0x1000), (0x80010034, 4), (0x80034008, 8)] {
            bus.register(
                MmioRange { base, len },
                Box::new(SharedMmioDevice::new(interrupts.clone())),
            )?;
        }
        let flash = OneNand::new(FLASH, self.media.clone(), state)?;
        if let Some(expected) = digest
            && expected != flash.media_identity()?
        {
            return Err(Error::InvalidConfig(
                "OneNAND checkpoint generation mismatch".into(),
            ));
        }
        let flash = Arc::new(Mutex::new(flash));
        bus.register(
            MmioRange {
                base: FLASH,
                len: onenand::WINDOW,
            },
            Box::new(SharedMmioDevice::new(flash.clone())),
        )?;
        bus.register(
            MmioRange {
                base: 0x8002_8000,
                len: 4,
            },
            Box::new(BootStrap),
        )?;
        Ok(Box::new(Platform {
            gpio,
            panel,
            flash,
            host: self.host.clone(),
            inputs,
            interrupts,
        }))
    }
}

impl Arm926Platform for Platform {
    fn input(&mut self, event: Command) -> Result<()> {
        match event {
            Command::Key { code, down } => {
                if down {
                    self.inputs.keys.insert(code);
                } else {
                    self.inputs.keys.remove(&code);
                }
            }
            Command::Serial { bytes } if bytes.len() <= 65536 - self.inputs.rx.len() => {
                self.inputs.rx.extend(bytes)
            }
            Command::Battery { mv } => self.inputs.battery_mv = Some(mv),
            Command::Accessory { name } if name.len() <= 64 => self.inputs.accessory = Some(name),
            _ => {
                return Err(Error::InvalidConfig(
                    "invalid or full GT-B2710 input".into(),
                ));
            }
        }
        Ok(())
    }
    fn tick(&mut self, now: u64, dcc: &mut Dcc) -> Result<Lines> {
        self.host.service_dcc(dcc, &mut self.inputs.rx);
        let frame = self
            .panel
            .lock()
            .map_err(|_| Error::Emulator("LCD lock poisoned".into()))?
            .frame();
        if let Some(pixels) = frame {
            self.host.publish(240, 320, 960, now, pixels)?;
        }
        let mut pic = self
            .interrupts
            .lock()
            .map_err(|_| Error::Emulator("interrupt lock poisoned".into()))?;
        pic.now = now;
        Ok(Lines {
            irq: pic.irq(),
            ..Default::default()
        })
    }
    fn save(&self) -> Result<Vec<u8>> {
        let flash = self
            .flash
            .lock()
            .map_err(|_| Error::Emulator("OneNAND lock poisoned".into()))?;
        let digest = flash.media_identity()?;
        let pic = self
            .interrupts
            .lock()
            .map_err(|_| Error::Emulator("interrupt lock poisoned".into()))?;
        let panel = self
            .panel
            .lock()
            .map_err(|_| Error::Emulator("LCD lock poisoned".into()))?;
        let gpio = self
            .gpio
            .lock()
            .map_err(|_| Error::Emulator("GPIO lock poisoned".into()))?;
        crate::codec::serialize_limited(
            &(&*gpio, &*panel, &*pic, &flash.state, digest, &self.inputs),
            MAX_SAVED,
        )
        .map_err(|e| Error::Emulator(e.to_string()))
    }
}
