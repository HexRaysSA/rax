//! PCI host bridge with type-1 configuration space access.
//!
//! Implements the classic x86 PCI configuration mechanism #1:
//!   * `0xCF8` CONFIG_ADDRESS: a 32-bit latch selecting (bus, device, function,
//!     register) of the config dword to access.
//!   * `0xCFC..=0xCFF` CONFIG_DATA: byte/word/dword reads & writes that route to
//!     the addressed config dword, honoring the byte offset within the dword.
//!
//! A registry of [`ConfigSpace`] entries keyed by (bus, device, function) lets
//! other PCI devices be attached. The host bridge itself lives at 00:00.0.
//! Unoccupied slots read back as all-ones (0xFFFFFFFF), exactly as real
//! hardware reports "no device present".
//!
//! BAR sizing is supported: when the guest writes 0xFFFFFFFF to a BAR register
//! and reads it back, the value is masked according to the BAR's registered
//! size and type bits, which is how firmware discovers the size of each region.

use super::bus::{IoDevice, MmioDevice};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
mod checkpoint;
pub use checkpoint::PciCheckpoint;

/// Interrupt delivery sink for PCI endpoints (INTx level lines and MSI).
pub trait PciIrqSink: Send + Sync {
    /// Assert or deassert an INTx line (GSI/ISA IRQ number).
    fn set_intx(&self, irq: u8, asserted: bool);
    /// Deliver an MSI message (address + data payload).
    fn send_msi(&self, addr: u64, data: u32);
}

#[cfg(test)]
mod config_tests;
#[cfg(test)]
mod ram_profile_tests;

/// PCI configuration space ports.
pub const PCI_CONFIG_ADDRESS: u16 = 0xcf8;
pub const PCI_CONFIG_DATA: u16 = 0xcfc;

/// Number of bytes in a single function's PCI configuration space.
pub const CONFIG_SPACE_SIZE: usize = 256;

/// Bit 31 of CONFIG_ADDRESS: when set, CONFIG_DATA accesses are enabled.
const CONFIG_ADDRESS_ENABLE: u32 = 1 << 31;

/// Offset of the first Base Address Register (BAR0) within config space.
const BAR0_OFFSET: usize = 0x10;
/// Header-type-0 has 6 BARs (BAR0..BAR5).
const NUM_BARS: usize = 6;
/// Offset of the Header-type-0 Expansion ROM Base Address Register.
pub const ROM_BAR_OFFSET: usize = 0x30;

/// Describes an Expansion ROM BAR (`0x30`) attached to a Header-type-0 function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomBar {
    /// Power-of-two window size in bytes (`>= 0x10000`, `>= bytes.len()`).
    pub size: u32,
    /// Immutable ROM image bytes (reads past `bytes.len()` return `0`).
    pub bytes: Arc<Vec<u8>>,
}

impl RomBar {
    pub fn new(bytes: Arc<Vec<u8>>) -> Self {
        let min_size = bytes.len().max(0x1_0000);
        let size = u32::try_from(min_size.next_power_of_two())
            .expect("PCI Expansion ROM size must fit in 32-bit BAR");
        Self { size, bytes }
    }

    fn size_mask(&self) -> u32 {
        !(self.size.wrapping_sub(1))
    }

    fn read_back(&self, raw: u32) -> u32 {
        let enable = raw & 1;
        if (raw & 0xFFFF_F800) == 0xFFFF_F800 {
            self.size_mask() | enable
        } else {
            (raw & self.size_mask()) | enable
        }
    }
}

/// Describes a single Base Address Register so that BAR sizing works.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar {
    /// Region length in bytes. Must be a power of two (PCI requirement). A
    /// length of 0 means the BAR is unused (decodes to 0).
    pub size: u32,
    /// Whether this is an I/O-space BAR (true) or a memory-space BAR (false).
    pub io: bool,
    /// For memory BARs: whether the region is prefetchable.
    pub prefetchable: bool,
    /// For memory BARs: whether it is a 64-bit BAR (consuming the next BAR slot
    /// as the high dword). I/O BARs are always 32-bit.
    pub bits64: bool,
}

impl Bar {
    /// A 32-bit memory BAR of the given size.
    pub fn mem32(size: u32) -> Self {
        Bar {
            size,
            io: false,
            prefetchable: false,
            bits64: false,
        }
    }

    /// A 32-bit prefetchable memory BAR of the given size.
    pub fn mem32_prefetch(size: u32) -> Self {
        Bar {
            size,
            io: false,
            prefetchable: true,
            bits64: false,
        }
    }

    /// A 64-bit memory BAR of the given size (consumes the next BAR slot).
    pub fn mem64(size: u32) -> Self {
        Bar {
            size,
            io: false,
            prefetchable: false,
            bits64: true,
        }
    }

    /// An I/O-space BAR of the given size.
    pub fn io(size: u32) -> Self {
        Bar {
            size,
            io: true,
            prefetchable: false,
            bits64: false,
        }
    }

    /// The low "type" bits stored in the BAR's least-significant bits.
    ///   * I/O BAR: bit0 = 1.
    ///   * Memory BAR: bit0 = 0, bits[2:1] = type (0 = 32-bit, 2 = 64-bit),
    ///     bit3 = prefetchable.
    fn type_bits(&self) -> u32 {
        if self.io {
            // Bit 0 = 1 marks I/O space; bit 1 is reserved (read 0).
            0x1
        } else {
            let mut bits = 0u32;
            if self.bits64 {
                bits |= 0b100; // type = 10b in bits[2:1]
            }
            if self.prefetchable {
                bits |= 0b1000;
            }
            bits
        }
    }

    /// The address mask reported when the guest probes the BAR with all-ones.
    /// The address bits above the size return `!(size-1)`, the low type bits
    /// are preserved, and the bits in between (within the size) read as zero.
    fn size_mask(&self) -> u32 {
        if self.size == 0 {
            return 0;
        }
        let addr_mask = !(self.size.wrapping_sub(1));
        // For I/O BARs the upper bits beyond bit 1 are address bits; for memory
        // BARs the address bits start at bit 4. The `size` is a power of two
        // that is always >= the type-bit region, so masking is uniform.
        (addr_mask & !low_bits_mask(self.io)) | self.type_bits()
    }

    /// Apply the BAR's read-back semantics to a raw 32-bit value the guest has
    /// written into the BAR dword. A raw value with all address bits set is
    /// treated as a size probe and returns [`size_mask`]; otherwise the value
    /// is the programmed base with its type bits forced to the correct value.
    fn read_back(&self, raw: u32) -> u32 {
        let low = low_bits_mask(self.io);
        // A "probe" sets every address bit (the low type bits are don't-care
        // during a probe). Detect it by checking the address-bit region.
        if (raw & !low) == (0xffff_ffffu32 & !low) {
            self.size_mask()
        } else {
            (raw & !low) | self.type_bits()
        }
    }
}

/// Mask covering the low type bits that are never part of the address: bits
/// [1:0] for I/O BARs, bits [3:0] for memory BARs.
fn low_bits_mask(io: bool) -> u32 {
    if io { 0b11 } else { 0b1111 }
}

/// A single PCI function's 256-byte configuration space plus BAR metadata used
/// for sizing. Registers a function via [`PciStub::add_function`].
#[derive(Clone)]
pub struct ConfigSpace {
    bytes: [u8; CONFIG_SPACE_SIZE],
    bars: [Option<Bar>; NUM_BARS],
    wmask: [u8; CONFIG_SPACE_SIZE],
    w1cmask: [u8; CONFIG_SPACE_SIZE],
    rom_bar: Option<RomBar>,
}

impl ConfigSpace {
    /// Create an empty config space (all zero, unrestricted write mask).
    pub fn new() -> Self {
        ConfigSpace {
            bytes: [0u8; CONFIG_SPACE_SIZE],
            bars: [None; NUM_BARS],
            wmask: [0xFF; CONFIG_SPACE_SIZE],
            w1cmask: [0x00; CONFIG_SPACE_SIZE],
            rom_bar: None,
        }
    }

    /// Build a typical header-type-0 device config space with standard PCI
    /// read-only and RW1C header write masks.
    pub fn device(vendor_id: u16, device_id: u16, class_code: u32, header_type: u8) -> Self {
        let mut cs = ConfigSpace::new();
        cs.set_u16(0x00, vendor_id);
        cs.set_u16(0x02, device_id);
        // 0x08 = revision, 0x09..0x0b = prog-if/subclass/class.
        cs.set_u8(0x09, (class_code & 0xff) as u8); // prog IF
        cs.set_u8(0x0a, ((class_code >> 8) & 0xff) as u8); // subclass
        cs.set_u8(0x0b, ((class_code >> 16) & 0xff) as u8); // base class
        cs.set_u8(0x0e, header_type);
        // Standard PCI Header Type 0/1 write masks:
        // Vendor/Device ID (0x00..0x04), Rev/Class (0x08..0x0C), Header Type (0x0E),
        // unimplemented BARs (0x10..0x28), Subsystem ID (0x2C..0x30),
        // unimplemented Expansion ROM BAR (0x30..0x34), Capabilities pointer (0x34),
        // Interrupt Pin (0x3D), and Min_Gnt/Max_Lat (0x3E..0x40) are read-only.
        // Implemented BARs and Expansion ROM BARs are handled in apply_guest_write_byte.
        cs.set_write_mask_range(0x00, 4, 0x00);
        cs.set_write_mask(0x04, 0xFF);
        cs.set_write_mask(0x05, 0x07);
        cs.set_write_mask(0x06, 0x00);
        cs.set_write_mask(0x07, 0x00);
        cs.set_w1c_mask(0x07, 0xF9);
        cs.set_write_mask_range(0x08, 4, 0x00);
        cs.set_write_mask(0x0E, 0x00);
        cs.set_write_mask_range(BAR0_OFFSET, NUM_BARS * 4, 0x00);
        cs.set_write_mask_range(0x2C, 4, 0x00);
        cs.set_write_mask_range(ROM_BAR_OFFSET, 4, 0x00);
        cs.set_write_mask(0x34, 0x00);
        cs.set_write_mask(0x3D, 0x00);
        cs.set_write_mask_range(0x3E, 2, 0x00);
        cs
    }

    /// Set the writable bit mask for a single config-space byte.
    pub fn set_write_mask(&mut self, offset: usize, mask: u8) {
        self.wmask[offset] = mask;
    }

    /// Set the writable bit mask for a contiguous slice of config space.
    pub fn set_write_mask_range(&mut self, start: usize, len: usize, mask: u8) {
        for slot in &mut self.wmask[start..start + len] {
            *slot = mask;
        }
    }

    /// Set the write-1-to-clear bit mask for a single config-space byte.
    pub fn set_w1c_mask(&mut self, offset: usize, mask: u8) {
        self.w1cmask[offset] = mask;
    }

    /// Attach an Expansion ROM BAR (`0x30..0x33`) to this function.
    pub fn set_rom_bar(&mut self, bytes: Arc<Vec<u8>>) {
        self.rom_bar = Some(RomBar::new(bytes));
    }

    /// Builder-style Expansion ROM BAR setter.
    pub fn with_rom_bar(mut self, bytes: Arc<Vec<u8>>) -> Self {
        self.set_rom_bar(bytes);
        self
    }

    /// Inspect raw config-space bytes (host-side / config hook use).
    pub fn raw_bytes(&self) -> &[u8; CONFIG_SPACE_SIZE] {
        &self.bytes
    }

    /// Apply a guest byte write at `offset`, honoring BAR raw probe storage,
    /// read-only masks, and write-1-to-clear masks.
    fn apply_guest_write_byte(&mut self, offset: usize, value: u8) {
        let is_bar = self.bar_at(offset).is_some()
            || (offset >= BAR0_OFFSET + 4
                && offset < BAR0_OFFSET + NUM_BARS * 4
                && self
                    .bars
                    .get((offset - BAR0_OFFSET) / 4 - 1)
                    .copied()
                    .flatten()
                    .is_some_and(|b| !b.io && b.bits64));
        let is_rom =
            self.rom_bar.is_some() && (ROM_BAR_OFFSET..ROM_BAR_OFFSET + 4).contains(&offset);
        if is_bar || is_rom {
            self.bytes[offset] = value;
            return;
        }
        let old = self.bytes[offset];
        let wm = self.wmask[offset];
        let w1c = self.w1cmask[offset];
        self.bytes[offset] = ((old & !wm) | (value & wm)) & !(value & w1c);
    }

    fn decoded_rom_window(&self) -> Option<(u64, u64, &Arc<Vec<u8>>)> {
        let rom = self.rom_bar.as_ref()?;
        let mem_decode = (self.get_u32(0x04) & 2) != 0;
        let raw = self.get_u32(ROM_BAR_OFFSET);
        let rom_enable = (raw & 1) != 0;
        let probing = (raw & 0xFFFF_F800) == 0xFFFF_F800;
        let base = u64::from(raw & rom.size_mask());
        if mem_decode && rom_enable && !probing && base != 0 {
            let end = base.checked_add(u64::from(rom.size))?;
            Some((base, end, &rom.bytes))
        } else {
            None
        }
    }

    /// Set a byte in config space.
    pub fn set_u8(&mut self, offset: usize, value: u8) {
        self.bytes[offset] = value;
    }

    /// Set a little-endian u16 in config space.
    pub fn set_u16(&mut self, offset: usize, value: u16) {
        self.bytes[offset] = (value & 0xff) as u8;
        self.bytes[offset + 1] = (value >> 8) as u8;
    }

    /// Set a little-endian u32 in config space.
    pub fn set_u32(&mut self, offset: usize, value: u32) {
        self.bytes[offset] = (value & 0xff) as u8;
        self.bytes[offset + 1] = ((value >> 8) & 0xff) as u8;
        self.bytes[offset + 2] = ((value >> 16) & 0xff) as u8;
        self.bytes[offset + 3] = ((value >> 24) & 0xff) as u8;
    }

    /// Read a little-endian u32 from config space.
    fn get_u32(&self, offset: usize) -> u32 {
        (self.bytes[offset] as u32)
            | ((self.bytes[offset + 1] as u32) << 8)
            | ((self.bytes[offset + 2] as u32) << 16)
            | ((self.bytes[offset + 3] as u32) << 24)
    }

    /// Register a BAR descriptor for sizing. `index` is 0..=5 (BAR0..BAR5).
    /// The BAR's low type bits are reflected into config space immediately so
    /// that reads before any probe still report the correct type.
    pub fn set_bar(&mut self, index: usize, bar: Bar) {
        assert!(index < NUM_BARS, "BAR index out of range");
        self.bars[index] = Some(bar);
        // Reflect the type bits into the config dword so reads see them.
        let off = BAR0_OFFSET + index * 4;
        let current = self.get_u32(off) & !low_bits_mask(bar.io);
        self.set_u32(off, current | bar.type_bits());
    }

    /// Builder-style BAR setter.
    pub fn with_bar(mut self, index: usize, bar: Bar) -> Self {
        self.set_bar(index, bar);
        self
    }

    /// Index of the BAR register that contains `offset`, if `offset` lies
    /// within the 6-BAR window and a BAR is registered there.
    fn bar_at(&self, offset: usize) -> Option<usize> {
        if offset < BAR0_OFFSET {
            return None;
        }
        let idx = (offset - BAR0_OFFSET) / 4;
        if idx < NUM_BARS && self.bars[idx].is_some() {
            Some(idx)
        } else {
            None
        }
    }
}

impl Default for ConfigSpace {
    fn default() -> Self {
        ConfigSpace::new()
    }
}

/// Key identifying a function on the PCI topology.
type FunctionKey = (u8, u8, u8);

/// Lock-free callback invoked after a completed guest config-space write on a
/// function. Callbacks must not re-enter `PciStub` or acquire device mutexes.
pub type ConfigWriteHook = Box<dyn FnMut(usize, &[u8; CONFIG_SPACE_SIZE]) + Send>;

/// PCI host bridge providing mechanism #1 configuration access.
///
/// The public name `PciStub` is retained for backwards-compatible registration,
/// but this is now a real host bridge rather than a stub.
pub struct PciStub {
    /// Latched CONFIG_ADDRESS value (port 0xCF8).
    address: u32,
    /// Registered functions keyed by (bus, device, function).
    functions: HashMap<FunctionKey, ConfigSpace>,
    /// Endpoints whose BAR-mapped register block routes to a device handler.
    endpoints: Vec<PciEndpoint>,
    /// Optional platform interrupt sink for PCI INTx / MSI notifications.
    irq_sink: Option<Arc<dyn PciIrqSink>>,
    /// Per-function callbacks triggered after guest config writes (e.g. PAM, PIRQ, PMBA).
    config_hooks: HashMap<FunctionKey, ConfigWriteHook>,
}

/// A BAR-mapped device handler living behind the host bridge.
pub enum PciHandler {
    Mmio(Box<dyn MmioDevice>),
    Pio(Box<dyn IoDevice>),
}

/// A PCI endpoint whose register block is reachable through one of its BARs.
/// The handler is fed BAR-*relative* offsets, so device models are constructed
/// with a zero base and the dynamic BAR address is applied here — letting the
/// guest reprogram the BAR freely.
///
/// The handler sits behind its own `Arc<Mutex<PciHandler>>` so concurrent vCPUs
/// can drop the bridge topology lock immediately after BAR lookup and lock
/// only the addressed endpoint.
struct PciEndpoint {
    key: FunctionKey,
    handler: Arc<Mutex<PciHandler>>,
    /// BAR index (0..=5) whose window maps the handler.
    bar_index: usize,
    /// BAR window size in bytes (power of two).
    bar_size: u64,
    /// Whether the mapping BAR is I/O space (else memory space).
    io: bool,
    /// Currently decoded + enabled base address of the BAR, or 0 when the BAR is
    /// unprogrammed, mid-size-probe, or its decode is disabled in COMMAND.
    current_base: u64,
}

impl PciStub {
    /// Construct a host bridge with the 440FX bridge at 00:00.0.
    pub fn new() -> Self {
        let mut pci = PciStub {
            address: 0,
            functions: HashMap::new(),
            endpoints: Vec::new(),
            irq_sink: None,
            config_hooks: HashMap::new(),
        };
        // Host bridge (Intel 440FX PMC) at bus 0, device 0, function 0.
        // Vendor 0x8086 (Intel), device 0x1237 (440FX), class 0x060000
        // (bridge / host bridge), header type 0.
        let bridge = ConfigSpace::device(0x8086, 0x1237, 0x06_00_00, 0x00);
        pci.add_function(0, 0, 0, bridge);
        pci
    }

    /// Attach an interrupt sink for PCI INTx / MSI delivery.
    pub fn set_irq_sink(&mut self, sink: Arc<dyn PciIrqSink>) {
        self.irq_sink = Some(sink);
    }

    /// Return the configured interrupt sink, if any.
    pub fn irq_sink(&self) -> Option<Arc<dyn PciIrqSink>> {
        self.irq_sink.clone()
    }

    /// Attach a PCI function's configuration space at (bus, device, function).
    pub fn add_function(&mut self, bus: u8, device: u8, function: u8, cs: ConfigSpace) {
        self.functions.insert((bus, device, function), cs);
    }

    /// Borrow a registered function's config space mutably (e.g. to customize
    /// masks or initial device registers before guest boot).
    pub fn function_config_mut(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
    ) -> Option<&mut ConfigSpace> {
        self.functions.get_mut(&(bus, device, function))
    }

    /// Register a lock-free hook invoked whenever the guest writes config space
    /// on `(bus, device, function)`.
    pub fn set_config_write_hook(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
        hook: impl FnMut(usize, &[u8; CONFIG_SPACE_SIZE]) + Send + 'static,
    ) {
        self.config_hooks
            .insert((bus, device, function), Box::new(hook));
    }

    /// Attach an additional memory-BAR endpoint to an already-registered function
    /// (for multi-BAR devices such as `StdVga` BAR0 + BAR2).
    pub fn attach_extra_mmio(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
        bar_index: usize,
        handler: Box<dyn MmioDevice>,
    ) {
        let key = (bus, device, function);
        let bar_size = self
            .functions
            .get(&key)
            .and_then(|cs| cs.bars.get(bar_index).copied().flatten())
            .map(|b| u64::from(b.size))
            .unwrap_or(0);
        self.endpoints.push(PciEndpoint {
            key,
            handler: Arc::new(Mutex::new(PciHandler::Mmio(handler))),
            bar_index,
            bar_size,
            io: false,
            current_base: 0,
        });
        self.recompute_bases();
    }

    /// Attach an additional I/O-BAR endpoint to an already-registered function.
    pub fn attach_extra_pio(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
        bar_index: usize,
        handler: Box<dyn IoDevice>,
    ) {
        let key = (bus, device, function);
        let bar_size = self
            .functions
            .get(&key)
            .and_then(|cs| cs.bars.get(bar_index).copied().flatten())
            .map(|b| u64::from(b.size))
            .unwrap_or(0);
        self.endpoints.push(PciEndpoint {
            key,
            handler: Arc::new(Mutex::new(PciHandler::Pio(handler))),
            bar_index,
            bar_size,
            io: true,
            current_base: 0,
        });
        self.recompute_bases();
    }

    /// Reset BAR decode/command registers and i440FX PAM registers on a hard
    /// platform reset (`0xCF9` with `SYS_RST=1`), notifying hooks.
    pub fn reset_for_hard_reset(&mut self) {
        for (&key, cs) in &mut self.functions {
            cs.set_u16(0x04, 0);
            for idx in 0..NUM_BARS {
                if let Some(bar) = cs.bars[idx] {
                    cs.set_u32(BAR0_OFFSET + idx * 4, bar.type_bits());
                }
            }
            if cs.rom_bar.is_some() {
                cs.set_u32(ROM_BAR_OFFSET, 0);
            }
            if key == (0, 0, 0) {
                for off in 0x59..=0x5F {
                    cs.bytes[off] = 0;
                }
                cs.bytes[0x72] = 0x02;
            }
            if key == (0, 1, 0) {
                for off in 0x60..=0x63 {
                    cs.bytes[off] = 0x80;
                }
            }
        }
        self.recompute_bases();
        for (&key, hook) in &mut self.config_hooks {
            if let Some(cs) = self.functions.get(&key) {
                hook(0, &cs.bytes);
            }
        }
    }

    /// Attach an endpoint with a memory-BAR-mapped MMIO register block. The
    /// handler receives BAR-relative offsets; build the device model with a zero
    /// base. `bar_index` must match a memory BAR registered on `cs`.
    pub fn attach_mmio(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
        cs: ConfigSpace,
        bar_index: usize,
        handler: Box<dyn MmioDevice>,
    ) {
        let bar_size = cs.bars[bar_index].map(|b| b.size as u64).unwrap_or(0);
        let key = (bus, device, function);
        self.functions.insert(key, cs);
        self.endpoints.push(PciEndpoint {
            key,
            handler: Arc::new(Mutex::new(PciHandler::Mmio(handler))),
            bar_index,
            bar_size,
            io: false,
            current_base: 0,
        });
        self.recompute_bases();
    }

    /// Attach an endpoint with an I/O-BAR-mapped register block. The handler
    /// receives BAR-relative ports; build the device model with a zero base.
    pub fn attach_pio(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
        cs: ConfigSpace,
        bar_index: usize,
        handler: Box<dyn IoDevice>,
    ) {
        let bar_size = cs.bars[bar_index].map(|b| b.size as u64).unwrap_or(0);
        let key = (bus, device, function);
        self.functions.insert(key, cs);
        self.endpoints.push(PciEndpoint {
            key,
            handler: Arc::new(Mutex::new(PciHandler::Pio(handler))),
            bar_index,
            bar_size,
            io: true,
            current_base: 0,
        });
        self.recompute_bases();
    }

    /// Decode one complete BAR window when refreshing live routing.
    fn decoded_base(functions: &HashMap<FunctionKey, ConfigSpace>, ep: &PciEndpoint) -> u64 {
        let Some(cs) = functions.get(&ep.key) else {
            return 0;
        };
        let Some(bar) = cs.bars.get(ep.bar_index).copied().flatten() else {
            return 0;
        };
        if bar.io != ep.io || u64::from(bar.size) != ep.bar_size || !bar.size.is_power_of_two() {
            return 0;
        }
        let offset = BAR0_OFFSET + ep.bar_index * 4;
        let raw = cs.get_u32(offset);
        let high = if !ep.io && bar.bits64 {
            if ep.bar_index + 1 >= NUM_BARS || cs.bars[ep.bar_index + 1].is_some() {
                return 0;
            }
            u64::from(cs.get_u32(offset + 4)) << 32
        } else {
            0
        };
        let low = low_bits_mask(ep.io);
        let base = (high | u64::from(raw & !low)) & !(ep.bar_size - 1);
        let decode = cs.get_u32(0x04) & if ep.io { 1 } else { 2 } != 0;
        let probing = raw & !low == u32::MAX & !low;
        if decode && base != 0 && !probing && base.checked_add(ep.bar_size).is_some() {
            base
        } else {
            0
        }
    }

    /// Recompute every endpoint's live BAR base from its config space. Called
    /// after any config write (cheap — there are only a handful of endpoints).
    fn recompute_bases(&mut self) {
        for ep in &mut self.endpoints {
            ep.current_base = Self::decoded_base(&self.functions, ep);
        }
    }

    /// The smallest..largest span covered by any currently-active *memory* BAR,
    /// or `None` when no memory endpoint is decoding. Used by the emulator MMU
    /// to know which physical range to divert from RAM to PCI.
    pub fn mmio_aperture(&self) -> Option<(u64, u64)> {
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for ep in &self.endpoints {
            if ep.io || ep.current_base == 0 {
                continue;
            }
            lo = lo.min(ep.current_base);
            hi = hi.max(ep.current_base + ep.bar_size);
        }
        for cs in self.functions.values() {
            if let Some((base, end, _)) = cs.decoded_rom_window() {
                lo = lo.min(base);
                hi = hi.max(end);
            }
        }
        if hi > lo { Some((lo, hi)) } else { None }
    }

    /// Exact live memory BAR windows; intervening RAM must remain ordinary RAM.
    pub fn mmio_ranges(&self) -> Vec<super::bus::MmioRange> {
        let mut ranges: Vec<_> = self
            .endpoints
            .iter()
            .filter(|ep| !ep.io && ep.current_base != 0)
            .map(|ep| super::bus::MmioRange {
                base: ep.current_base,
                len: ep.bar_size,
            })
            .collect();
        for cs in self.functions.values() {
            if let Some((base, end, _)) = cs.decoded_rom_window() {
                ranges.push(super::bus::MmioRange {
                    base,
                    len: end - base,
                });
            }
        }
        ranges
    }

    fn resolve_rom_mmio(&self, addr: u64) -> Option<(u64, Arc<Vec<u8>>)> {
        for cs in self.functions.values() {
            if let Some((base, end, bytes)) = cs.decoded_rom_window() {
                if addr >= base && addr < end {
                    return Some((base, bytes.clone()));
                }
            }
        }
        None
    }

    fn read_rom_bytes(base: u64, bytes: &[u8], addr: u64, data: &mut [u8]) {
        let start = (addr - base) as usize;
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = bytes.get(start + i).copied().unwrap_or(0);
        }
    }

    fn resolve_mmio(&self, addr: u64) -> Option<(u64, u64, Arc<Mutex<PciHandler>>)> {
        for ep in &self.endpoints {
            if ep.io || ep.current_base == 0 {
                continue;
            }
            let limit = ep.current_base + ep.bar_size;
            if addr >= ep.current_base && addr < limit {
                return Some((ep.current_base, limit, ep.handler.clone()));
            }
        }
        None
    }

    fn resolve_pio(&self, port: u16) -> Option<(u16, Arc<Mutex<PciHandler>>)> {
        for ep in &self.endpoints {
            if !ep.io || ep.current_base == 0 {
                continue;
            }
            let end = ep.current_base + ep.bar_size;
            if (port as u64) >= ep.current_base && (port as u64) < end {
                return Some((ep.current_base as u16, ep.handler.clone()));
            }
        }
        None
    }

    /// Lock `bridge` only for BAR lookup, release it, then dispatch an MMIO
    /// read to the target endpoint under its per-endpoint lock.
    pub fn mmio_read_via(
        bridge: &Mutex<Self>,
        addr: u64,
        data: &mut [u8],
    ) -> rax_core::error::Result<bool> {
        let (resolved, rom) = {
            let guard = bridge
                .lock()
                .map_err(|_| rax_core::error::Error::Emulator("MMIO PCI lock poisoned".into()))?;
            match guard.resolve_mmio(addr) {
                Some(ep) => (Some(ep), None),
                None => (None, guard.resolve_rom_mmio(addr)),
            }
        };
        if let Some((base, _, handler)) = resolved {
            let mut guard = handler.lock().map_err(|_| {
                rax_core::error::Error::Emulator("PCI endpoint lock poisoned".into())
            })?;
            if let PciHandler::Mmio(h) = &mut *guard {
                h.read(addr - base, data);
                return Ok(true);
            }
            return Ok(false);
        }
        if let Some((base, bytes)) = rom {
            Self::read_rom_bytes(base, &bytes, addr, data);
            return Ok(true);
        }
        Ok(false)
    }

    /// Lock `bridge` only for BAR lookup, release it, then dispatch an MMIO
    /// write to the target endpoint under its per-endpoint lock.
    pub fn mmio_write_via(
        bridge: &Mutex<Self>,
        addr: u64,
        data: &[u8],
    ) -> rax_core::error::Result<bool> {
        let (resolved, is_rom) = {
            let guard = bridge
                .lock()
                .map_err(|_| rax_core::error::Error::Emulator("MMIO PCI lock poisoned".into()))?;
            match guard.resolve_mmio(addr) {
                Some(ep) => (Some(ep), false),
                None => (None, guard.resolve_rom_mmio(addr).is_some()),
            }
        };
        if let Some((base, _, handler)) = resolved {
            let mut guard = handler.lock().map_err(|_| {
                rax_core::error::Error::Emulator("PCI endpoint lock poisoned".into())
            })?;
            if let PciHandler::Mmio(h) = &mut *guard {
                h.write(addr - base, data);
                return Ok(true);
            }
            return Ok(false);
        }
        Ok(is_rom)
    }

    /// Lock `bridge` only for BAR lookup, release it, then dispatch an MMIO
    /// read-modify-write to the target endpoint under its per-endpoint lock.
    pub fn mmio_rmw_via(
        bridge: &Mutex<Self>,
        addr: u64,
        size: u8,
        operation: super::bus::MmioRmwOp,
    ) -> rax_core::error::Result<Option<Vec<u8>>> {
        operation.validate(size)?;
        let end = addr
            .checked_add(u64::from(size))
            .ok_or_else(|| rax_core::error::Error::InvalidConfig("PCI RMW extent wraps".into()))?;
        let resolved = bridge
            .lock()
            .map_err(|_| rax_core::error::Error::Emulator("MMIO PCI lock poisoned".into()))?
            .resolve_mmio(addr);
        let Some((base, limit, handler)) = resolved else {
            return Ok(None);
        };
        if end > limit {
            return Err(rax_core::error::Error::InvalidConfig(
                "PCI RMW crosses BAR boundary".into(),
            ));
        }
        let mut guard = handler
            .lock()
            .map_err(|_| rax_core::error::Error::Emulator("PCI endpoint lock poisoned".into()))?;
        if let PciHandler::Mmio(h) = &mut *guard {
            return h.read_modify_write(addr - base, size, operation).map(Some);
        }
        Ok(None)
    }

    /// Lock `bridge` only for BAR lookup, release it, then dispatch a PIO read.
    pub fn io_read_via(bridge: &Mutex<Self>, port: u16) -> Option<u8> {
        let (base, handler) = bridge.lock().ok()?.resolve_pio(port)?;
        let mut guard = handler.lock().ok()?;
        if let PciHandler::Pio(h) = &mut *guard {
            return Some(h.read(port - base));
        }
        None
    }

    /// Lock `bridge` only for BAR lookup, release it, then dispatch a PIO write.
    pub fn io_write_via(bridge: &Mutex<Self>, port: u16, value: u8) -> bool {
        let Some((base, handler)) = bridge.lock().ok().and_then(|b| b.resolve_pio(port)) else {
            return false;
        };
        if let Ok(mut guard) = handler.lock() {
            if let PciHandler::Pio(h) = &mut *guard {
                h.write(port - base, value);
                return true;
            }
        }
        false
    }

    /// Keep one endpoint lock across the complete scalar transaction.
    pub fn mmio_read_modify_write(
        &mut self,
        addr: u64,
        size: u8,
        operation: super::bus::MmioRmwOp,
    ) -> rax_core::error::Result<Option<Vec<u8>>> {
        operation.validate(size)?;
        let end = addr
            .checked_add(u64::from(size))
            .ok_or_else(|| rax_core::error::Error::InvalidConfig("PCI RMW extent wraps".into()))?;
        for ep in &self.endpoints {
            if ep.io || ep.current_base == 0 {
                continue;
            }
            let limit = ep.current_base + ep.bar_size;
            if addr >= ep.current_base && addr < limit {
                if end > limit {
                    return Err(rax_core::error::Error::InvalidConfig(
                        "PCI RMW crosses BAR boundary".into(),
                    ));
                }
                let mut guard = ep.handler.lock().map_err(|_| {
                    rax_core::error::Error::Emulator("PCI endpoint lock poisoned".into())
                })?;
                if let PciHandler::Mmio(handler) = &mut *guard {
                    return handler
                        .read_modify_write(addr - ep.current_base, size, operation)
                        .map(Some);
                }
            }
        }
        Ok(None)
    }

    /// Route an MMIO read to the endpoint whose memory BAR covers `addr`.
    /// Returns true (and fills `data`) when handled.
    pub fn mmio_read(&mut self, addr: u64, data: &mut [u8]) -> bool {
        for ep in &self.endpoints {
            if ep.io || ep.current_base == 0 {
                continue;
            }
            let end = ep.current_base + ep.bar_size;
            if addr >= ep.current_base && addr < end {
                if let Ok(mut guard) = ep.handler.lock() {
                    if let PciHandler::Mmio(h) = &mut *guard {
                        h.read(addr - ep.current_base, data);
                        return true;
                    }
                }
            }
        }
        if let Some((base, bytes)) = self.resolve_rom_mmio(addr) {
            Self::read_rom_bytes(base, &bytes, addr, data);
            return true;
        }
        false
    }

    /// Route an MMIO write to the endpoint whose memory BAR covers `addr`.
    pub fn mmio_write(&mut self, addr: u64, data: &[u8]) -> bool {
        for ep in &self.endpoints {
            if ep.io || ep.current_base == 0 {
                continue;
            }
            let end = ep.current_base + ep.bar_size;
            if addr >= ep.current_base && addr < end {
                if let Ok(mut guard) = ep.handler.lock() {
                    if let PciHandler::Mmio(h) = &mut *guard {
                        h.write(addr - ep.current_base, data);
                        return true;
                    }
                }
            }
        }
        self.resolve_rom_mmio(addr).is_some()
    }

    /// Route an I/O-port read to the endpoint whose I/O BAR covers `port`.
    pub fn io_read(&mut self, port: u16) -> Option<u8> {
        for ep in &self.endpoints {
            if !ep.io || ep.current_base == 0 {
                continue;
            }
            let end = ep.current_base + ep.bar_size;
            if (port as u64) >= ep.current_base && (port as u64) < end {
                if let Ok(mut guard) = ep.handler.lock() {
                    if let PciHandler::Pio(h) = &mut *guard {
                        return Some(h.read(port - ep.current_base as u16));
                    }
                }
            }
        }
        None
    }

    /// Route an I/O-port write to the endpoint whose I/O BAR covers `port`.
    /// Returns true when handled.
    pub fn io_write(&mut self, port: u16, value: u8) -> bool {
        for ep in &self.endpoints {
            if !ep.io || ep.current_base == 0 {
                continue;
            }
            let end = ep.current_base + ep.bar_size;
            if (port as u64) >= ep.current_base && (port as u64) < end {
                if let Ok(mut guard) = ep.handler.lock() {
                    if let PciHandler::Pio(h) = &mut *guard {
                        h.write(port - ep.current_base as u16, value);
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Decode the currently latched CONFIG_ADDRESS into its components.
    /// Returns `None` when the enable bit (bit 31) is clear.
    fn decode_address(&self) -> Option<DecodedAddress> {
        if self.address & CONFIG_ADDRESS_ENABLE == 0 {
            return None;
        }
        Some(DecodedAddress {
            bus: ((self.address >> 16) & 0xff) as u8,
            device: ((self.address >> 11) & 0x1f) as u8,
            function: ((self.address >> 8) & 0x07) as u8,
            // register index in dwords -> byte offset (bits [7:2]).
            register: (self.address & 0xfc) as usize,
        })
    }

    /// Read the addressed config dword for the currently latched address,
    /// applying BAR-sizing semantics. Returns 0xFFFFFFFF for unoccupied slots
    /// or when the address is not enabled.
    fn read_config_dword(&self) -> u32 {
        let decoded = match self.decode_address() {
            Some(d) => d,
            None => return 0xffff_ffff,
        };
        let cs = match self
            .functions
            .get(&(decoded.bus, decoded.device, decoded.function))
        {
            Some(cs) => cs,
            None => return 0xffff_ffff,
        };
        let raw = cs.get_u32(decoded.register);
        if decoded.register == ROM_BAR_OFFSET {
            if let Some(ref rom) = cs.rom_bar {
                return rom.read_back(raw);
            }
        }
        // If the register is a registered BAR, apply BAR read-back semantics
        // (size-mask on probe, type bits forced) to the raw stored value.
        match cs.bar_at(decoded.register) {
            Some(idx) => cs.bars[idx].expect("bar_at guarantees Some").read_back(raw),
            None => raw,
        }
    }

    /// Atomically read `data.len()` bytes starting at `port` (`0xCF8..=0xCFF`).
    pub fn read_config_port(&self, port: u16, data: &mut [u8]) {
        let dword = if (PCI_CONFIG_DATA..=0xcff).contains(&port) {
            Some(self.read_config_dword())
        } else {
            None
        };
        for (i, slot) in data.iter_mut().enumerate() {
            let p = port.wrapping_add(i as u16);
            *slot = match p {
                PCI_CONFIG_ADDRESS..=0xcfb => {
                    let offset = (p - PCI_CONFIG_ADDRESS) as usize;
                    ((self.address >> (offset * 8)) & 0xff) as u8
                }
                PCI_CONFIG_DATA..=0xcff => {
                    let byte = (p - PCI_CONFIG_DATA) as usize;
                    let val = dword.unwrap_or_else(|| self.read_config_dword());
                    ((val >> (byte * 8)) & 0xff) as u8
                }
                _ => 0xff,
            };
        }
    }

    /// Atomically write `data` starting at `port` (`0xCF8..=0xCFF`), applying
    /// write masks, updating BAR routing once, and invoking any config hook once.
    pub fn write_config_port(&mut self, port: u16, data: &[u8]) {
        if (PCI_CONFIG_ADDRESS..=0xcfb).contains(&port) {
            for (i, &value) in data.iter().enumerate() {
                let p = port.wrapping_add(i as u16);
                if (PCI_CONFIG_ADDRESS..=0xcfb).contains(&p) {
                    let offset = (p - PCI_CONFIG_ADDRESS) as usize;
                    let mask = !(0xffu32 << (offset * 8));
                    self.address = (self.address & mask) | ((value as u32) << (offset * 8));
                }
            }
            return;
        }
        if !(PCI_CONFIG_DATA..=0xcff).contains(&port) {
            return;
        }
        let Some(decoded) = self.decode_address() else {
            return;
        };
        let key = (decoded.bus, decoded.device, decoded.function);
        let first_offset = decoded.register + (port - PCI_CONFIG_DATA) as usize;
        {
            let Some(cs) = self.functions.get_mut(&key) else {
                return;
            };
            for (i, &value) in data.iter().enumerate() {
                let p = port.wrapping_add(i as u16);
                if (PCI_CONFIG_DATA..=0xcff).contains(&p) {
                    let byte = (p - PCI_CONFIG_DATA) as usize;
                    cs.apply_guest_write_byte(decoded.register + byte, value);
                }
            }
        }
        if !self.endpoints.is_empty() {
            self.recompute_bases();
        }
        if let Some(hook) = self.config_hooks.get_mut(&key) {
            if let Some(cs) = self.functions.get(&key) {
                hook(first_offset, &cs.bytes);
            }
        }
    }

    /// Write a single byte into CONFIG_DATA via the byte-wise IoDevice API.
    fn write_config_byte(&mut self, byte_in_dword: usize, value: u8) {
        let Some(decoded) = self.decode_address() else {
            return;
        };
        let key = (decoded.bus, decoded.device, decoded.function);
        let offset = decoded.register + byte_in_dword;
        {
            let Some(cs) = self.functions.get_mut(&key) else {
                return;
            };
            cs.apply_guest_write_byte(offset, value);
        }
        if !self.endpoints.is_empty() {
            self.recompute_bases();
        }
        if let Some(hook) = self.config_hooks.get_mut(&key) {
            if let Some(cs) = self.functions.get(&key) {
                hook(offset, &cs.bytes);
            }
        }
    }
}

impl Default for PciStub {
    fn default() -> Self {
        PciStub::new()
    }
}

/// Decoded form of the CONFIG_ADDRESS latch.
struct DecodedAddress {
    bus: u8,
    device: u8,
    function: u8,
    /// Dword-aligned byte offset into config space (bits [7:2] of the address).
    register: usize,
}

impl IoDevice for PciStub {
    fn read(&mut self, port: u16) -> u8 {
        match port {
            // CONFIG_ADDRESS: return the latched value, byte by byte.
            PCI_CONFIG_ADDRESS..=0xcfb => {
                let offset = (port - PCI_CONFIG_ADDRESS) as usize;
                ((self.address >> (offset * 8)) & 0xff) as u8
            }
            // CONFIG_DATA: route to the addressed config dword, honoring the
            // byte offset within the dword (port 0xCFC..=0xCFF maps to byte
            // 0..=3 of the dword).
            PCI_CONFIG_DATA..=0xcff => {
                let byte = (port - PCI_CONFIG_DATA) as usize;
                let dword = self.read_config_dword();
                ((dword >> (byte * 8)) & 0xff) as u8
            }
            _ => 0xff,
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        match port {
            // CONFIG_ADDRESS latch: assemble the 32-bit value byte by byte.
            PCI_CONFIG_ADDRESS..=0xcfb => {
                let offset = (port - PCI_CONFIG_ADDRESS) as usize;
                let mask = !(0xffu32 << (offset * 8));
                self.address = (self.address & mask) | ((value as u32) << (offset * 8));
            }
            // CONFIG_DATA: write one byte with masks and hook notification.
            PCI_CONFIG_DATA..=0xcff => {
                let byte = (port - PCI_CONFIG_DATA) as usize;
                self.write_config_byte(byte, value);
            }
            _ => {}
        }
    }
}

impl PciStub {
    /// Like [`read_config_dword`] but without BAR-sizing fallback to all-ones
    /// for unoccupied slots; used as the merge base for partial writes so that
    /// a byte write does not clobber the rest of the dword. For unoccupied
    /// slots this returns 0 (a subsequent write is a no-op anyway).
    fn read_raw_config_dword(&self) -> u32 {
        let decoded = match self.decode_address() {
            Some(d) => d,
            None => return 0,
        };
        match self
            .functions
            .get(&(decoded.bus, decoded.device, decoded.function))
        {
            Some(cs) => cs.get_u32(decoded.register),
            None => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a CONFIG_ADDRESS latch value from its components.
    fn make_address(bus: u8, device: u8, function: u8, register: u8) -> u32 {
        CONFIG_ADDRESS_ENABLE
            | ((bus as u32) << 16)
            | (((device as u32) & 0x1f) << 11)
            | (((function as u32) & 0x07) << 8)
            | ((register as u32) & 0xfc)
    }

    /// Write a 32-bit value to CONFIG_ADDRESS via the byte-wise IoDevice API.
    fn set_address(pci: &mut PciStub, addr: u32) {
        for i in 0..4 {
            pci.write(PCI_CONFIG_ADDRESS + i, (addr >> (i * 8)) as u8);
        }
    }

    /// Read a dword from CONFIG_DATA via the byte-wise IoDevice API.
    fn read_data_dword(pci: &mut PciStub) -> u32 {
        let mut v = 0u32;
        for i in 0..4 {
            v |= (pci.read(PCI_CONFIG_DATA + i) as u32) << (i * 8);
        }
        v
    }

    /// Write a dword to CONFIG_DATA via the byte-wise IoDevice API.
    fn write_data_dword(pci: &mut PciStub, value: u32) {
        for i in 0..4 {
            pci.write(PCI_CONFIG_DATA + i, (value >> (i * 8)) as u8);
        }
    }

    #[test]
    fn address_latch_decode() {
        let mut pci = PciStub::new();
        let addr = make_address(0x12, 0x1f, 0x07, 0x3c);
        set_address(&mut pci, addr);
        assert_eq!(pci.address, addr);

        let decoded = pci.decode_address().expect("enable bit is set");
        assert_eq!(decoded.bus, 0x12);
        assert_eq!(decoded.device, 0x1f);
        assert_eq!(decoded.function, 0x07);
        assert_eq!(decoded.register, 0x3c);

        // With the enable bit clear, decode returns None.
        set_address(&mut pci, addr & !CONFIG_ADDRESS_ENABLE);
        assert!(pci.decode_address().is_none());
    }

    #[test]
    fn address_latch_byte_writes_assemble() {
        let mut pci = PciStub::new();
        // Write the latch one byte at a time and confirm assembly.
        pci.write(0xcf8, 0x08);
        pci.write(0xcf9, 0x00);
        pci.write(0xcfa, 0x00);
        pci.write(0xcfb, 0x80);
        assert_eq!(pci.address, 0x8000_0008);
        // And byte reads return the same bytes.
        assert_eq!(pci.read(0xcf8), 0x08);
        assert_eq!(pci.read(0xcfb), 0x80);
    }

    #[test]
    fn host_bridge_vendor_device_class() {
        let mut pci = PciStub::new();

        // Register 0x00: device_id:vendor_id.
        set_address(&mut pci, make_address(0, 0, 0, 0x00));
        let dword = read_data_dword(&mut pci);
        assert_eq!(dword & 0xffff, 0x8086, "vendor id");
        assert_eq!((dword >> 16) & 0xffff, 0x1237, "device id");

        // Register 0x08: class_code:revision. Class lives in bytes [1..3].
        set_address(&mut pci, make_address(0, 0, 0, 0x08));
        let dword = read_data_dword(&mut pci);
        let class = (dword >> 8) & 0xff_ffff;
        assert_eq!(class, 0x06_00_00, "host bridge class code");

        // Header type at 0x0e == 0.
        set_address(&mut pci, make_address(0, 0, 0, 0x0c));
        let dword = read_data_dword(&mut pci);
        let header_type = (dword >> 16) & 0xff;
        assert_eq!(header_type, 0x00);
    }

    #[test]
    fn config_data_byte_word_dword_access() {
        let mut pci = PciStub::new();
        set_address(&mut pci, make_address(0, 0, 0, 0x00));

        // Byte access at each offset within the dword (0xCFC..=0xCFF).
        assert_eq!(pci.read(0xcfc), 0x86); // vendor low
        assert_eq!(pci.read(0xcfd), 0x80); // vendor high
        assert_eq!(pci.read(0xcfe), 0x37); // device low
        assert_eq!(pci.read(0xcff), 0x12); // device high

        // Word access: vendor at 0xCFC, device at 0xCFE.
        let vendor = (pci.read(0xcfc) as u16) | ((pci.read(0xcfd) as u16) << 8);
        assert_eq!(vendor, 0x8086);
        let device = (pci.read(0xcfe) as u16) | ((pci.read(0xcff) as u16) << 8);
        assert_eq!(device, 0x1237);

        // Dword access.
        assert_eq!(read_data_dword(&mut pci), 0x1237_8086);
    }

    #[test]
    fn config_data_partial_write_preserves_dword() {
        let mut pci = PciStub::new();
        // Use a scratch register that is freely writable (command/status at
        // 0x04 is fine for the bridge in our model since it has no special
        // handling). Point at register 0x40 (device-specific, all zero).
        set_address(&mut pci, make_address(0, 0, 0, 0x40));
        write_data_dword(&mut pci, 0xdead_beef);
        assert_eq!(read_data_dword(&mut pci), 0xdead_beef);

        // Now overwrite only the second byte (offset 0xCFD) and confirm the
        // rest of the dword is preserved.
        pci.write(0xcfd, 0x11);
        assert_eq!(read_data_dword(&mut pci), 0xdead_11ef);

        // Word write at the high half.
        pci.write(0xcfe, 0x22);
        pci.write(0xcff, 0x33);
        assert_eq!(read_data_dword(&mut pci), 0x3322_11ef);
    }

    #[test]
    fn unoccupied_slot_reads_all_ones() {
        let mut pci = PciStub::new();
        // Device 5 is not registered.
        set_address(&mut pci, make_address(0, 5, 0, 0x00));
        assert_eq!(read_data_dword(&mut pci), 0xffff_ffff);

        // A different unoccupied bus too.
        set_address(&mut pci, make_address(3, 0, 0, 0x00));
        assert_eq!(read_data_dword(&mut pci), 0xffff_ffff);

        // Reads with the enable bit clear also report all-ones.
        set_address(
            &mut pci,
            make_address(0, 0, 0, 0x00) & !CONFIG_ADDRESS_ENABLE,
        );
        assert_eq!(read_data_dword(&mut pci), 0xffff_ffff);
    }

    #[test]
    fn add_function_registers_device() {
        let mut pci = PciStub::new();
        let dev = ConfigSpace::device(0x1af4, 0x1000, 0x02_00_00, 0x00);
        pci.add_function(0, 3, 0, dev);

        set_address(&mut pci, make_address(0, 3, 0, 0x00));
        let dword = read_data_dword(&mut pci);
        assert_eq!(dword & 0xffff, 0x1af4); // virtio vendor
        assert_eq!((dword >> 16) & 0xffff, 0x1000); // virtio-net device
    }

    #[test]
    fn bar_sizing_mem32() {
        let mut pci = PciStub::new();
        // 64 KiB 32-bit memory BAR at BAR0.
        let dev =
            ConfigSpace::device(0x1af4, 0x1000, 0x02_00_00, 0x00).with_bar(0, Bar::mem32(0x1_0000));
        pci.add_function(0, 4, 0, dev);

        // Before probing, BAR0 reads back with just the type bits (memory,
        // 32-bit, non-prefetchable == 0).
        set_address(&mut pci, make_address(0, 4, 0, BAR0_OFFSET as u8));
        assert_eq!(read_data_dword(&mut pci), 0x0000_0000);

        // Probe: write all-ones, read the size mask.
        write_data_dword(&mut pci, 0xffff_ffff);
        let mask = read_data_dword(&mut pci);
        // 64 KiB => size bits low 16 are zero, address bits above are ones,
        // and the low 4 type bits are zero (mem, 32-bit, non-prefetch).
        assert_eq!(mask, 0xffff_0000);

        // Programming a real base address keeps the type bits clear.
        write_data_dword(&mut pci, 0xfeed_0000);
        assert_eq!(read_data_dword(&mut pci), 0xfeed_0000);
    }

    #[test]
    fn bar_sizing_io() {
        let mut pci = PciStub::new();
        // 256-byte I/O BAR at BAR1.
        let dev = ConfigSpace::device(0x1af4, 0x1000, 0x02_00_00, 0x00).with_bar(1, Bar::io(0x100));
        pci.add_function(0, 6, 0, dev);

        let bar1_off = (BAR0_OFFSET + 4) as u8;
        // Type bits: I/O BAR has bit0 set.
        set_address(&mut pci, make_address(0, 6, 0, bar1_off));
        assert_eq!(read_data_dword(&mut pci), 0x0000_0001);

        // Probe for size.
        write_data_dword(&mut pci, 0xffff_ffff);
        let mask = read_data_dword(&mut pci);
        // 256-byte region: address bits above bit 8 are ones, bit 0 = 1 (I/O),
        // bits [7:1] within the size are zero.
        assert_eq!(mask, 0xffff_ff01);
    }

    #[test]
    fn bar_sizing_mem64_prefetch() {
        let mut pci = PciStub::new();
        // 1 MiB prefetchable 64-bit memory BAR at BAR2.
        let dev = ConfigSpace::device(0x1af4, 0x1000, 0x02_00_00, 0x00)
            .with_bar(2, Bar::mem64(0x10_0000));
        pci.add_function(0, 7, 0, dev);

        let bar2_off = (BAR0_OFFSET + 8) as u8;
        set_address(&mut pci, make_address(0, 7, 0, bar2_off));
        // Type bits: bit0=0 (mem), bits[2:1]=10b (64-bit) => 0b100.
        assert_eq!(read_data_dword(&mut pci) & 0xf, 0b100);

        write_data_dword(&mut pci, 0xffff_ffff);
        let mask = read_data_dword(&mut pci);
        // 1 MiB: low 20 bits within the size are zero except the 64-bit type
        // bit (0b100); upper bits are ones.
        assert_eq!(mask, 0xfff0_0000 | 0b100);
    }

    #[test]
    fn config_space_helpers_roundtrip() {
        let mut cs = ConfigSpace::new();
        cs.set_u8(0x10, 0x12);
        cs.set_u16(0x20, 0xbeef);
        cs.set_u32(0x30, 0xdead_beef);
        assert_eq!(cs.bytes[0x10], 0x12);
        assert_eq!(cs.get_u32(0x20) & 0xffff, 0xbeef);
        assert_eq!(cs.get_u32(0x30), 0xdead_beef);
    }
}
