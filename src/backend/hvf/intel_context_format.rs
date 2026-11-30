//! Portable, bounded native Intel CPU and VM producer records.
use super::intel_hvf_io::{mmio, port_io};
use super::intel_hvf_projection::{self as projection, Read};
use super::intel_hvf_registers::{hv_vmx_vmcs_field_t as V, hv_x86_reg_t as R};
use super::intel_hvf_xsave::{DEFAULT_MXCSR_MASK, Layout, MAX_IMAGE};
use crate::error::{Error, Result};
use crate::vm::snapshot::EmulatorState;
use crate::vm::vcpu::{CpuState, VcpuExit, X86_64CpuState};
use serde::{Deserialize, Serialize};

#[cfg(test)]
#[path = "intel_context_tests.rs"]
pub(crate) mod tests;

const CPU_TAG: &[u8; 8] = b"RAXHVI02";
const DEADLINE_CPU_TAG: &[u8; 8] = b"RAXHVI03";
const DATA_CPU_TAG: &[u8; 8] = b"RAXHVI04";
const DATA_DEADLINE_CPU_TAG: &[u8; 8] = b"RAXHVI05";
const LEGACY_CPU_TAG: &[u8; 8] = b"RAXHVI01";
const VM_TAG: &[u8; 8] = b"RAXHVG02";
const TOPOLOGY_VM_TAG: &[u8; 8] = b"RAXHVG03";
const LEGACY_VM_TAG: &[u8; 8] = b"RAXHVG01";
const CPU_LIMIT: usize = MAX_IMAGE + 128 * 1024;
const VM_LIMIT: usize = 64 * 1024 * 1024;
pub(crate) const MAX_CPU_CONTEXT: u64 =
    (CPU_LIMIT + 8 + crate::devices::lapic::tsc_deadline::Image::BYTES) as u64;
pub(crate) const STAR: u32 = 0xc000_0081;
pub(crate) const LSTAR: u32 = 0xc000_0082;
pub(crate) const CSTAR: u32 = 0xc000_0083;
pub(crate) const FMASK: u32 = 0xc000_0084;
pub(crate) const KERNEL_GS_BASE: u32 = 0xc000_0102;
pub(crate) const TSC_AUX: u32 = 0xc000_0103;
pub(crate) const MSRS: &[u32] = &[STAR, LSTAR, CSTAR, FMASK, KERNEL_GS_BASE, TSC_AUX];
pub(crate) const MONITOR_TRAP: u64 = 1 << 27;
const NMI_WINDOW: u64 = 1 << 22;
const VIRTUAL_NMIS: u64 = 1 << 5;
const NMI_EXITING: u64 = 1 << 3;
const BLOCKING_BY_NMI: u64 = 1 << 3;
pub(crate) const DEBUG_EXCEPTIONS: u64 = (1 << 1) | (1 << 3);

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidConfig(format!("native Intel context: {message}"))
}

/// Error payload for architectural events supplied by the guest or VMM.
/// See Intel SDM Vol. 3A Table 7-1 and Vol. 3C §29.2.4.
pub(crate) fn entry_event_requires_error_code(kind: u64, vector: u64, cr0: u64) -> bool {
    kind == 3 && cr0 & 1 != 0 && matches!(vector, 8 | 10..=14 | 17 | 21)
}
fn check_error(value: &Option<String>) -> Result<()> {
    if value.as_ref().is_some_and(|error| error.len() > 16 * 1024) {
        Err(invalid("error payload exceeds its limit"))
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Register {
    pub id: u32,
    pub value: u64,
}

fn bank(registers: &[Register], ids: &[u32]) -> Result<()> {
    if registers
        .iter()
        .map(|register| register.id)
        .ne(ids.iter().copied())
    {
        return Err(invalid("register bank differs from its admitted schema"));
    }
    Ok(())
}
pub(crate) fn value(registers: &[Register], id: u32) -> Result<u64> {
    registers
        .binary_search_by_key(&id, |register| register.id)
        .map(|index| registers[index].value)
        .map_err(|_| invalid(format_args!("missing register {id:#x}")))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Cpuid {
    pub leaf: u32,
    pub subleaf: u32,
    pub words: [u32; 4],
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Identity {
    pub maximum_basic: u32,
    pub maximum_extended: u32,
    pub vendor: [u8; 12],
    pub brand: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Capabilities {
    pub pin: u64,
    pub primary: u64,
    pub secondary: u64,
    pub entry: u64,
    pub misc: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Profile {
    pub identity: Identity,
    pub host: Vec<Cpuid>,
    pub xsave: Layout,
    pub capabilities: Capabilities,
    pub fields: Vec<u32>,
    pub controls: Vec<Register>,
    pub tsc_hz: Option<u64>,
}

fn control(capability: u64, value: u64) -> Result<()> {
    let required = u64::from(capability as u32);
    let allowed = capability >> 32;
    if required & !allowed != 0 || value & required != required || value & !allowed != 0 {
        return Err(invalid("VMX controls violate their capability masks"));
    }
    Ok(())
}

impl Profile {
    pub fn virtual_nmis(&self) -> bool {
        self.controls.iter().any(|register| {
            register.id == V::VMCS_CTRL_PIN_BASED as u32 && register.value & VIRTUAL_NMIS != 0
        })
    }

    fn accepts_mxcsr_mask(&self, saved: u32) -> bool {
        let available = self.xsave.mxcsr_mask;
        saved == available || (saved == DEFAULT_MXCSR_MASK && available == 0xffff)
    }

    fn accepts_saved_profile(&self, saved: &Self) -> bool {
        if self.xsave.mxcsr_mask == saved.xsave.mxcsr_mask {
            return self == saved;
        }
        if !self.accepts_mxcsr_mask(saved.xsave.mxcsr_mask) {
            return false;
        }
        // Older producers used the architectural default when the SDK image
        // reported zero, even when the CPU implemented DAZ. Match every other
        // field and allow that conservative mask on a DAZ-capable target.
        let mut compatible = self.clone();
        compatible.xsave.mxcsr_mask = saved.xsave.mxcsr_mask;
        &compatible == saved
    }

    pub fn validate(&self) -> Result<()> {
        self.xsave.validate()?;
        if self.identity.brand.len() != 48
            || self.host.len() > 96
            || self.host.is_empty()
            || self.tsc_hz == Some(0)
        {
            return Err(invalid("invalid CPU identity or host profile"));
        }
        if self
            .host
            .windows(2)
            .any(|pair| (pair[0].leaf, pair[0].subleaf) >= (pair[1].leaf, pair[1].subleaf))
        {
            return Err(invalid("host CPUID table is not ordered and unique"));
        }
        let candidates = vmcs_candidates();
        if self.fields.windows(2).any(|pair| pair[0] >= pair[1])
            || self.fields.iter().any(|id| !candidates.contains(id))
            || candidates
                .iter()
                .any(|id| !optional_field(*id) && !self.fields.contains(id))
        {
            return Err(invalid("SDK VMCS field schema is incomplete or unknown"));
        }
        bank(&self.controls, &policy_fields())?;
        self.check_controls(&self.controls, true)?;
        Ok(())
    }

    fn check_controls(&self, fields: &[Register], policy: bool) -> Result<()> {
        for (id, capability) in [
            (V::VMCS_CTRL_PIN_BASED as u32, self.capabilities.pin),
            (V::VMCS_CTRL_CPU_BASED as u32, self.capabilities.primary),
            (V::VMCS_CTRL_CPU_BASED2 as u32, self.capabilities.secondary),
            (
                V::VMCS_CTRL_VMENTRY_CONTROLS as u32,
                self.capabilities.entry,
            ),
        ] {
            let current = value(fields, id)?;
            control(capability, current)?;
            if !policy {
                let dynamic = match id {
                    id if id == V::VMCS_CTRL_CPU_BASED as u32 => {
                        MONITOR_TRAP | (1 << 2) | NMI_WINDOW
                    }
                    id if id == V::VMCS_CTRL_VMENTRY_CONTROLS as u32 => 1 << 9,
                    _ => 0,
                };
                if (current ^ value(&self.controls, id)?) & !dynamic != 0 {
                    return Err(invalid("saved controls differ from the producer policy"));
                }
            }
        }
        let pin = value(fields, V::VMCS_CTRL_PIN_BASED as u32)?;
        let primary = value(fields, V::VMCS_CTRL_CPU_BASED as u32)?;
        if (pin & VIRTUAL_NMIS != 0 && pin & NMI_EXITING == 0)
            || (primary & NMI_WINDOW != 0 && pin & VIRTUAL_NMIS == 0)
        {
            return Err(invalid(
                "saved NMI controls violate their VM-entry dependencies",
            ));
        }
        if !policy {
            for id in [V::VMCS_CTRL_CR0_MASK as u32, V::VMCS_CTRL_CR4_MASK as u32] {
                if value(fields, id)? != value(&self.controls, id)? {
                    return Err(invalid("saved control-register masks differ from policy"));
                }
            }
            let id = V::VMCS_CTRL_EXC_BITMAP as u32;
            if (value(fields, id)? ^ value(&self.controls, id)?) & !DEBUG_EXCEPTIONS != 0 {
                return Err(invalid("saved exception intercepts differ from policy"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Packet {
    PortRead {
        port: u16,
        size: u8,
    },
    PortWrite {
        port: u16,
        data: Vec<u8>,
    },
    Read {
        address: u64,
        size: u8,
    },
    Write {
        address: u64,
        data: Vec<u8>,
    },
    Rmw {
        address: u64,
        size: u8,
        operation: crate::devices::bus::MmioRmwOp,
    },
    // Appended to preserve historical positional variant discriminants.
    StringWrite {
        address: u64,
        data: Vec<u8>,
        progress: mmio::StringProgress,
    },
    XmmRead {
        address: u64,
    },
    XmmWrite {
        address: u64,
        data: [u8; 16],
    },
    YmmRead {
        address: u64,
    },
    YmmWrite {
        address: u64,
        data: [u8; 32],
    },
    F16cWrite {
        address: u64,
        data: Vec<u8>,
        store: mmio::f16c::Store,
        status: u32,
    },
}
impl Packet {
    pub fn from_exit(exit: &VcpuExit) -> Result<Self> {
        Ok(match exit {
            VcpuExit::IoIn { port, size } => Self::PortRead {
                port: *port,
                size: *size,
            },
            VcpuExit::IoOut { port, data } => Self::PortWrite {
                port: *port,
                data: data.clone(),
            },
            VcpuExit::MmioRead { addr, size: 16 } => Self::XmmRead { address: *addr },
            VcpuExit::MmioRead {
                addr,
                size: mmio::YMM_BYTES,
            } => Self::YmmRead { address: *addr },
            VcpuExit::MmioRead { addr, size } => Self::Read {
                address: *addr,
                size: *size,
            },
            VcpuExit::MmioWrite { addr, data } if data.len() == 16 => Self::XmmWrite {
                address: *addr,
                data: data.as_slice().try_into().expect("16-byte operand"),
            },
            VcpuExit::MmioWrite { addr, data } if data.len() == usize::from(mmio::YMM_BYTES) => {
                Self::YmmWrite {
                    address: *addr,
                    data: data.as_slice().try_into().expect("32-byte operand"),
                }
            }
            VcpuExit::MmioWrite { addr, data } => Self::Write {
                address: *addr,
                data: data.clone(),
            },
            VcpuExit::MmioRmw {
                addr,
                size,
                operation,
            } => Self::Rmw {
                address: *addr,
                size: *size,
                operation: *operation,
            },
            _ => return Err(invalid("non-I/O exit in native transaction")),
        })
    }
    pub fn exit(&self) -> VcpuExit {
        match self {
            Self::PortRead { port, size } => VcpuExit::IoIn {
                port: *port,
                size: *size,
            },
            Self::PortWrite { port, data } => VcpuExit::IoOut {
                port: *port,
                data: data.clone(),
            },
            Self::Read { address, size } => VcpuExit::MmioRead {
                addr: *address,
                size: *size,
            },
            Self::Write { address, data }
            | Self::StringWrite { address, data, .. }
            | Self::F16cWrite { address, data, .. } => VcpuExit::MmioWrite {
                addr: *address,
                data: data.clone(),
            },
            Self::XmmRead { address } => VcpuExit::MmioRead {
                addr: *address,
                size: 16,
            },
            Self::XmmWrite { address, data } => VcpuExit::MmioWrite {
                addr: *address,
                data: data.to_vec(),
            },
            Self::YmmRead { address } => VcpuExit::MmioRead {
                addr: *address,
                size: mmio::YMM_BYTES,
            },
            Self::YmmWrite { address, data } => VcpuExit::MmioWrite {
                addr: *address,
                data: data.to_vec(),
            },
            Self::Rmw {
                address,
                size,
                operation,
            } => VcpuExit::MmioRmw {
                addr: *address,
                size: *size,
                operation: *operation,
            },
        }
    }
    pub fn validate(&self) -> Result<()> {
        let (address, size, port) = match self {
            Self::PortRead { size, .. } => (None, usize::from(*size), true),
            Self::PortWrite { data, .. } => (None, data.len(), true),
            Self::Read { address, size } => (Some(*address), usize::from(*size), false),
            Self::Write { address, data } => (Some(*address), data.len(), false),
            Self::XmmRead { address } | Self::XmmWrite { address, .. } => {
                (Some(*address), 16, false)
            }
            Self::YmmRead { address } | Self::YmmWrite { address, .. } => {
                (Some(*address), usize::from(mmio::YMM_BYTES), false)
            }
            Self::StringWrite {
                address,
                data,
                progress,
            } => {
                progress.validate().map_err(invalid)?;
                (Some(*address), data.len(), false)
            }
            Self::F16cWrite {
                address,
                data,
                store,
                ..
            } => {
                if data.len() != usize::from(store.source.memory_size()) {
                    return Err(invalid("invalid F16C output width"));
                }
                (Some(*address), data.len(), false)
            }
            Self::Rmw {
                address,
                size,
                operation,
            } => {
                operation.validate(*size)?;
                (Some(*address), usize::from(*size), false)
            }
        };
        let wide_rmw = matches!(self, Self::Rmw { size: 16, address, .. } if address & 15 == 0);
        let vector = matches!(
            self,
            Self::XmmRead { .. }
                | Self::XmmWrite { .. }
                | Self::YmmRead { .. }
                | Self::YmmWrite { .. }
                | Self::F16cWrite { .. }
        );
        if !(matches!(size, 1 | 2 | 4 | 8) || wide_rmw || vector)
            || (port && size == 8)
            || address.is_some_and(|address| address.checked_add(size as u64).is_none())
        {
            return Err(invalid("invalid native I/O width or address"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct DebugState {
    pub enabled: bool,
    pub completed: bool,
    pub failure: Option<String>,
}

/// Host binding retained for exact destination rollback. Forward imports use
/// the logical guest time point and establish a new host epoch instead.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ClockBinding {
    pub offset: i64,
    pub pending: Option<(u64, bool)>,
    pub epoch: Option<u64>,
}
impl ClockBinding {
    pub fn at(&self, anchor: u64) -> u64 {
        match self.pending {
            None => anchor.wrapping_add(self.offset as u64),
            Some((point, false)) => point,
            Some((point, true)) => self.epoch.map_or(point, |epoch| {
                point.wrapping_add(anchor.wrapping_sub(epoch))
            }),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Context {
    /// Producer guarantee for pending MMIO data-debug synthesis. This is
    /// encoded by the producer tag, leaving the historical body unchanged.
    #[serde(skip)]
    pub mmio_debug_complete: bool,
    /// Older producers never implemented deadline writes. Their absent image
    /// imports an unarmed timer; new records preserve its full shared owner.
    #[serde(skip)]
    pub deadline: Option<crate::devices::lapic::tsc_deadline::Image>,
    pub id: u32,
    pub profile: Profile,
    pub public: X86_64CpuState,
    pub emulator: EmulatorState,
    pub registers: Vec<Register>,
    pub vmcs: Vec<Register>,
    pub msrs: Vec<Register>,
    pub fp: Vec<u8>,
    pub tpr: u32,
    pub priority_failure: Option<String>,
    pub apic_base: u64,
    pub halted: bool,
    pub shutdown: bool,
    pub anchor: u64,
    pub guest_tsc: u64,
    pub clock: ClockBinding,
    pub port_input: port_io::InputState,
    pub mmio_input: mmio::InputState,
    pub request: Option<Packet>,
    pub output: Option<(Packet, u64)>,
    pub output_failure: Option<String>,
    pub execution_failure: Option<String>,
    pub restore_failure: Option<String>,
    pub debug: DebugState,
}

impl Read for Context {
    fn register(&self, id: u32) -> Result<u64> {
        if id == R::HV_X86_TPR as u32 {
            Ok(u64::from(self.tpr))
        } else {
            value(&self.registers, id)
        }
    }
    fn vmcs(&self, id: u32) -> Result<u64> {
        value(&self.vmcs, id)
    }
    fn msr(&self, id: u32) -> Result<u64> {
        value(&self.msrs, id)
    }
}

impl Context {
    pub fn projection(&self) -> Result<(X86_64CpuState, EmulatorState)> {
        let mut regs = projection::registers(self)?;
        let sregs = projection::systems(self)?;
        let mut emulator = self.profile.xsave.project(&self.fp, &mut regs)?;
        emulator.kernel_gs_base = self.msr(KERNEL_GS_BASE)?;
        emulator.tsc_aux = self.msr(TSC_AUX)? as u32;
        // This field is authoritative software-owned architectural state;
        // the SDK provides no VMCS or MSR interface for guest PAT.
        if !crate::isa::x86_64::execute::system::is_valid_pat(self.emulator.pat) {
            return Err(invalid("invalid architectural PAT state"));
        }
        emulator.pat = self.emulator.pat;
        emulator.misc_enable = 0x0085_0089;
        emulator.halted = self.halted;
        emulator.interrupt_inhibit =
            self.vmcs(V::VMCS_GUEST_INTERRUPTIBILITY_STATE as u32)? & 3 != 0;
        Ok((X86_64CpuState { regs, sregs }, emulator))
    }
    pub fn validate(&self) -> Result<()> {
        if self.deadline.is_some_and(|image| !image.valid()) {
            return Err(invalid("armed deadline outside deadline mode"));
        }
        self.profile.validate()?;
        if self.clock.at(self.anchor) != self.guest_tsc {
            return Err(invalid("guest time point differs from its clock binding"));
        }
        bank(&self.registers, &register_ids())?;
        bank(&self.vmcs, &self.profile.fields)?;
        bank(&self.msrs, MSRS)?;
        self.profile.check_controls(&self.vmcs, false)?;
        self.validate_entry_event()?;
        self.profile.xsave.validate_image(&self.fp)?;
        if self.tpr > 255
            || self.msr(TSC_AUX)? >> 32 != 0
            || !crate::isa::x86_64::identity::valid_apic_base(self.apic_base)
        {
            return Err(invalid(
                "invalid priority, APIC base or TSC auxiliary state",
            ));
        }
        let cr0 = self.vmcs(V::VMCS_GUEST_CR0 as u32)?;
        let cr4 = self.vmcs(V::VMCS_GUEST_CR4 as u32)?;
        let xcr0 = self.register(R::HV_X86_XCR0 as u32)?;
        if xcr0 & !7 != 0 || xcr0 & 1 == 0 || (xcr0 & 4 != 0 && xcr0 & 2 == 0) {
            return Err(invalid("XCR0 differs from the advertised guest profile"));
        }
        let ymm_io = matches!(self.request, Some(Packet::YmmRead { .. }))
            || matches!(self.output, Some((Packet::YmmWrite { .. }, _)));
        if ymm_io && (!self.mmio_debug_complete || !mmio::ymm_enabled(cr4, xcr0)) {
            return Err(invalid(
                "saved YMM access lacks AVX state or native MMIO provenance",
            ));
        }
        if let Some(encoding) = self.mmio_input.captured_vector_encoding()
            && (!self.mmio_debug_complete
                || (encoding.needs_avx() && !mmio::ymm_enabled(cr4, xcr0)))
        {
            return Err(invalid(
                "saved vector input lacks native MMIO provenance or AVX state",
            ));
        }
        if self.mmio_input.pending_x87_control()
            && (!self.mmio_debug_complete
                || !mmio::x87_enabled(cr0)
                || (self.mmio_input.failure().is_none()
                    && self.profile.xsave.read_x87_words(&self.fp)?.1 & 0x80 != 0))
        {
            return Err(invalid(
                "saved x87 control input differs from native guest FP state",
            ));
        }
        if let Some((vex, mask)) = self.mmio_input.captured_mxcsr()
            && (!self.mmio_debug_complete
                || !self.profile.accepts_mxcsr_mask(mask)
                || !mmio::mxcsr_enabled(
                    vex,
                    cr0,
                    cr4,
                    xcr0,
                    self.register(R::HV_X86_RFLAGS as u32)?,
                ))
        {
            return Err(invalid(
                "saved MXCSR input differs from native guest FP state",
            ));
        }
        if self.halted && self.vmcs(V::VMCS_GUEST_ACTIVITY_STATE as u32)? != 1 {
            return Err(invalid("halted owner differs from guest HLT activity"));
        }
        if self.debug.completed && !self.debug.enabled {
            return Err(invalid("host step completion without a host step request"));
        }
        if self.debug.failure.is_none()
            && (self.vmcs(V::VMCS_CTRL_CPU_BASED as u32)? & MONITOR_TRAP != 0) != self.debug.enabled
        {
            return Err(invalid(
                "host step owner differs from the VMCS monitor-trap bit",
            ));
        }
        for error in [
            &self.priority_failure,
            &self.output_failure,
            &self.execution_failure,
            &self.restore_failure,
            &self.debug.failure,
        ] {
            check_error(error)?;
        }
        self.port_input.validate_checkpoint().map_err(invalid)?;
        self.mmio_input.validate_checkpoint().map_err(invalid)?;
        let port = self.port_input.descriptor();
        let mmio = self.mmio_input.descriptor();
        if port.is_some() && mmio.is_some() {
            return Err(invalid("two native inputs are pending"));
        }
        match (&self.request, port, mmio) {
            (None, None, None) => (),
            (Some(Packet::PortRead { port, size }), Some(input), None)
                if *port == input.io.port && *size == input.io.size =>
            {
                ()
            }
            (Some(Packet::Read { size, .. }), None, Some((expected, None)))
                if *size == expected =>
            {
                ()
            }
            (Some(Packet::XmmRead { .. }), None, Some((16, None))) if self.mmio_debug_complete => {
                ()
            }
            (Some(Packet::YmmRead { .. }), None, Some((mmio::YMM_BYTES, None))) => (),
            (
                Some(Packet::Rmw {
                    size, operation, ..
                }),
                None,
                Some((expected, Some(op))),
            ) if *size == expected && *operation == op => (),
            _ => {
                return Err(invalid(
                    "pending input differs from its exported device request",
                ));
            }
        }
        if let Some(request) = &self.request {
            request.validate()?;
        }
        let regs = &self.public.regs;
        let sregs = &self.public.sregs;
        let code = mmio::code_width(sregs.efer, sregs.cs.l, sregs.cs.db);
        if let Some(input) = self.mmio_input.captured_f16c() {
            let current = self.profile.xsave.read_mxcsr(&self.fp)?;
            // A host error after writing the FP image may retain accrued IE.
            let permitted_change = u32::from(self.mmio_input.failure().is_some());
            if !self.mmio_debug_complete
                || !input.target.valid(code)
                || !mmio::mxcsr_enabled(true, cr0, cr4, xcr0, regs.rflags)
                || input.osxmmexcpt != mmio::osxmmexcpt(cr4)
                || (current ^ input.mxcsr) & !permitted_change != 0
                || input.mxcsr & !current != 0
            {
                return Err(invalid(
                    "native F16C input differs from its saved CPU boundary",
                ));
            }
        }
        if let Some((input, reply)) = self.mmio_input.captured_packed_convert() {
            let current = self.profile.xsave.read_mxcsr(&self.fp)?;
            if !self.mmio_debug_complete
                || !mmio::mxcsr_enabled(
                    input.target.encoding().needs_avx(),
                    cr0,
                    cr4,
                    xcr0,
                    regs.rflags,
                )
                || !input.matches_cpu(code, current, cr4, reply)
            {
                return Err(invalid(
                    "native packed conversion input differs from its saved CPU boundary",
                ));
            }
        }
        if let Some((input, reply)) = self.mmio_input.captured_scalar_convert() {
            let layout = &self.profile.xsave;
            if !self.mmio_debug_complete
                || !mmio::mxcsr_enabled(input.target.vex(), cr0, cr4, xcr0, regs.rflags)
                || !input.matches_cpu(
                    code,
                    layout.read_mxcsr(&self.fp)?,
                    cr4,
                    &layout.read_xmm(&self.fp, input.target.source_register())?,
                    reply,
                )
            {
                return Err(invalid(
                    "native scalar conversion input differs from its saved CPU boundary",
                ));
            }
        }
        let registers = [
            regs.rax, regs.rcx, regs.rdx, regs.rbx, regs.rsp, regs.rbp, regs.rsi, regs.rdi,
            regs.r8, regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15,
        ];
        if let Some((input, reply)) = self.mmio_input.captured_fp_to_integer() {
            let current = self.profile.xsave.read_mxcsr(&self.fp)?;
            if !self.mmio_debug_complete
                || !mmio::mxcsr_enabled(input.target.vex, cr0, cr4, xcr0, regs.rflags)
                || !input.matches_cpu(code, current, cr4, &registers, reply)
            {
                return Err(invalid(
                    "native scalar FP-to-integer input differs from its saved CPU boundary",
                ));
            }
        }
        if !self
            .mmio_input
            .scalar_frontier_matches(&registers, regs.rflags, code, cr0 & 1 != 0)
        {
            return Err(invalid(
                "native scalar MMIO operation differs from its saved CPU boundary",
            ));
        }
        if self.port_input.failure().is_none()
            && port.is_some_and(|input| input.original_rax != regs.rax)
        {
            return Err(invalid(
                "native port input differs from its saved accumulator",
            ));
        }
        if !self
            .mmio_input
            .vector_frontier_matches(&registers, regs.rflags, code, |index| {
                self.profile.xsave.read_xmm(&self.fp, index)
            })?
        {
            return Err(invalid(
                "native vector MMIO input differs from its saved CPU boundary",
            ));
        }
        if let Some(load) = self.mmio_input.string_load() {
            if !self.mmio_debug_complete
                || (load.size == 8 && code != 64)
                || (self.mmio_input.failure().is_none()
                    && (load.original_rax != regs.rax
                        || !load
                            .progress
                            .matches_frontier(regs.rsi, regs.rcx, regs.rflags, code)))
            {
                return Err(invalid("native LODS differs from its saved CPU boundary"));
            }
        }
        if let Some(scan) = self.mmio_input.string_scan() {
            if !self.mmio_debug_complete
                || (scan.size == 8 && code != 64)
                || (self.mmio_input.failure().is_none()
                    && !scan.matches_scan_frontier(regs.rax, regs.rcx, regs.rdi, regs.rflags, code))
            {
                return Err(invalid("native SCAS differs from its saved CPU boundary"));
            }
        }
        if let Some((packet, length)) = &self.output {
            packet.validate()?;
            if let Packet::PortWrite { data, .. } = packet
                && data.as_slice() != &regs.rax.to_le_bytes()[..data.len()]
            {
                return Err(invalid(
                    "native port output differs from its saved accumulator",
                ));
            }
            if let Packet::StringWrite { data, progress, .. } = packet {
                if !self.mmio_debug_complete
                    || progress.length != *length
                    || (data.len() == 8 && code != 64)
                    || (self.output_failure.is_none()
                        && (!progress.matches_frontier(regs.rdi, regs.rcx, regs.rflags, code)
                            || data.as_slice() != &regs.rax.to_le_bytes()[..data.len()]))
                {
                    return Err(invalid("native STOS differs from its saved CPU boundary"));
                }
            }
            if matches!(packet, Packet::XmmWrite { .. }) && !self.mmio_debug_complete {
                return Err(invalid("whole-XMM output lacks native MMIO provenance"));
            }
            if let Packet::F16cWrite {
                data,
                store,
                status,
                ..
            } = packet
            {
                if !self.mmio_debug_complete
                    || !(6..=15).contains(length)
                    || !store.source.valid(code)
                    || !mmio::mxcsr_enabled(true, cr0, cr4, xcr0, regs.rflags)
                {
                    return Err(invalid("invalid native F16C output continuation"));
                }
                let layout = &self.profile.xsave;
                let mxcsr = layout.read_mxcsr(&self.fp)?;
                let vector = store.source.read(
                    |i| layout.read_xmm(&self.fp, i),
                    |i| layout.read_ymm(&self.fp, i),
                )?;
                let (expected, computed) = store.convert(&vector, mxcsr);
                if data != &expected
                    || *status != computed
                    || mmio::simd_fp_fault(*status, mxcsr, mmio::osxmmexcpt(cr4)).is_some()
                {
                    return Err(invalid(
                        "native F16C output differs from its saved CPU boundary",
                    ));
                }
            }
            if !matches!(
                packet,
                Packet::PortWrite { .. }
                    | Packet::Write { .. }
                    | Packet::StringWrite { .. }
                    | Packet::XmmWrite { .. }
                    | Packet::YmmWrite { .. }
                    | Packet::F16cWrite { .. }
            ) || !(1..=15).contains(length)
                || self.request.is_some()
            {
                return Err(invalid("invalid native output continuation"));
            }
        }
        let (mut public, emulator) = self.projection()?;
        if (self.public.sregs.cr0, self.public.sregs.cr4) == (cr0, cr4) {
            // Historical checkpoints exported the complete backing pair.
            public.sregs.cr0 = cr0;
            public.sregs.cr4 = cr4;
        }
        if encode_projection(&public, &emulator)?
            != encode_projection(&self.public, &self.emulator)?
        {
            return Err(invalid(
                "architectural projection differs from its native record",
            ));
        }
        Ok(())
    }

    fn validate_entry_event(&self) -> Result<()> {
        const VALID: u64 = 1 << 31;
        const DELIVER_ERROR: u64 = 1 << 11;
        const ZERO_LENGTH_INJECTION: u64 = 1 << 30;
        let info = self.vmcs(V::VMCS_CTRL_VMENTRY_IRQ_INFO as u32)?;
        if info & VALID == 0 {
            return Ok(());
        }

        // Intel SDM Vol. 3C §28.2.1.3 (event fields) and §28.3.1 (guest state).
        let kind = (info >> 8) & 7;
        let vector = info & 0xff;
        let kind_and_vector_valid = match kind {
            2 => vector == 2,
            3 => vector <= 31,
            7 => vector == 0 && (self.profile.capabilities.primary >> 32) & MONITOR_TRAP != 0,
            _ => kind != 1,
        };
        if info & !(VALID | 0xfff) != 0 || !kind_and_vector_valid {
            return Err(invalid("invalid queued VM-entry event information"));
        }
        // Check the architectural payload produced by fault injection or IDT
        // vectoring (SDM Vol. 3A Table 7-1 and Vol. 3C §29.2.4).
        let delivers_error = info & DELIVER_ERROR != 0;
        let cr0 = self.vmcs(V::VMCS_GUEST_CR0 as u32)?;
        let expects_error = entry_event_requires_error_code(kind, vector, cr0);
        if delivers_error != expects_error
            || (delivers_error
                && self.vmcs(V::VMCS_CTRL_VMENTRY_EXCEPTION_ERROR as u32)? > u64::from(u16::MAX))
        {
            return Err(invalid("invalid queued VM-entry exception error code"));
        }
        if matches!(kind, 4..=6) {
            let length = self.vmcs(V::VMCS_CTRL_VMENTRY_INSTRUCTION_LENGTH as u32)?;
            if length > 15
                || (length == 0 && self.profile.capabilities.misc & ZERO_LENGTH_INJECTION == 0)
            {
                return Err(invalid("invalid queued VM-entry instruction length"));
            }
        }

        let activity = self.vmcs(V::VMCS_GUEST_ACTIVITY_STATE as u32)?;
        let allowed = match activity {
            0 => true,
            1 => matches!((kind, vector), (0 | 2 | 7, _) | (3, 1 | 18)),
            2 => matches!((kind, vector), (2, _) | (3, 18)),
            _ => false,
        };
        if !allowed {
            return Err(invalid(
                "queued VM-entry event conflicts with guest activity",
            ));
        }
        let blocking = self.vmcs(V::VMCS_GUEST_INTERRUPTIBILITY_STATE as u32)?;
        let rflags = self.register(R::HV_X86_RFLAGS as u32)?;
        if (matches!(kind, 0 | 2) && blocking & 3 != 0)
            || (kind == 0 && rflags & (1 << 9) == 0)
            || (kind == 2 && self.profile.virtual_nmis() && blocking & BLOCKING_BY_NMI != 0)
        {
            return Err(invalid("queued VM-entry event is blocked by guest state"));
        }
        Ok(())
    }

    pub fn admit(
        &self,
        id: u32,
        profile: &Profile,
        public: &CpuState,
        emulator: &EmulatorState,
    ) -> Result<()> {
        self.validate()?;
        let CpuState::X86_64(public) = public else {
            return Err(invalid("CPU kind differs from native Intel producer"));
        };
        if self.id != id
            || !profile.accepts_saved_profile(&self.profile)
            || encode_projection(public, emulator)?
                != encode_projection(&self.public, &self.emulator)?
        {
            return Err(invalid("target CPU/profile or public projection differs"));
        }
        let entry_event = self.vmcs(V::VMCS_CTRL_VMENTRY_IRQ_INFO as u32)?;
        let event_kind = (1 << 31) | (7 << 8);
        if !profile.virtual_nmis() && entry_event & event_kind == (1 << 31) | (2 << 8) {
            return Err(invalid("queued NMI requires virtual-NMI blocking"));
        }
        Ok(())
    }

    /// Old producers did not track virtual-NMI blocking. An unblocked
    /// record can adopt the destination's single new policy bit. A saved
    /// physical-NMI block cannot be interpreted as a guest virtual block.
    pub fn migrate_virtual_nmis(&mut self, destination: &Profile) -> Result<()> {
        if self.profile.virtual_nmis() || !destination.virtual_nmis() {
            return Ok(());
        }
        let id = V::VMCS_CTRL_PIN_BASED as u32;
        let mut prior = destination.clone();
        let pin = prior
            .controls
            .iter_mut()
            .find(|register| register.id == id)
            .ok_or_else(|| invalid("target NMI pin policy is absent"))?;
        pin.value &= !VIRTUAL_NMIS;
        if !prior.accepts_saved_profile(&self.profile) {
            return Ok(());
        }
        if self.vmcs(V::VMCS_GUEST_INTERRUPTIBILITY_STATE as u32)? & BLOCKING_BY_NMI != 0 {
            return Err(invalid("legacy physical-NMI blocking is ambiguous"));
        }
        let pin = self
            .vmcs
            .iter_mut()
            .find(|register| register.id == id)
            .ok_or_else(|| invalid("legacy NMI pin policy is absent"))?;
        pin.value |= VIRTUAL_NMIS;
        self.profile.controls = destination.controls.clone();
        Ok(())
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let tag = match (self.mmio_debug_complete, self.deadline.is_some()) {
            (false, false) => CPU_TAG,
            (false, true) => DEADLINE_CPU_TAG,
            (true, false) => DATA_CPU_TAG,
            (true, true) => DATA_DEADLINE_CPU_TAG,
        };
        let mut raw = tag.to_vec();
        raw.extend(crate::codec::serialize_limited(self, CPU_LIMIT).map_err(invalid)?);
        if let Some(deadline) = self.deadline {
            raw.extend(deadline.encode());
        }
        Ok(raw)
    }
    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() as u64 > MAX_CPU_CONTEXT {
            return Err(invalid("CPU record exceeds its byte limit"));
        }
        let deadline_body = raw
            .strip_prefix(DATA_DEADLINE_CPU_TAG)
            .map(|body| (body, true))
            .or_else(|| raw.strip_prefix(DEADLINE_CPU_TAG).map(|body| (body, false)));
        let (raw, legacy, deadline, mmio_debug_complete) =
            if let Some((raw, complete)) = deadline_body {
                let length = raw
                    .len()
                    .checked_sub(crate::devices::lapic::tsc_deadline::Image::BYTES)
                    .ok_or_else(|| invalid("truncated deadline producer"))?;
                let (body, trailer) = raw.split_at(length);
                let image = crate::devices::lapic::tsc_deadline::Image::decode(trailer)
                    .ok_or_else(|| invalid("invalid deadline producer"))?;
                (body, false, Some(image), complete)
            } else if let Some(raw) = raw.strip_prefix(DATA_CPU_TAG) {
                (raw, false, None, true)
            } else if let Some(raw) = raw.strip_prefix(CPU_TAG) {
                (raw, false, None, false)
            } else if let Some(raw) = raw.strip_prefix(LEGACY_CPU_TAG) {
                (raw, true, None, false)
            } else {
                return Err(invalid("unknown CPU producer/version"));
            };
        let mut context: Self =
            crate::codec::deserialize_limited::<_, CPU_LIMIT>(raw).map_err(invalid)?;
        context.deadline = deadline;
        context.mmio_debug_complete = mmio_debug_complete;
        if legacy {
            context.migrate_fixed_pat_legacy()?;
        }
        context.validate()?;
        Ok(context)
    }

    fn migrate_fixed_pat_legacy(&mut self) -> Result<()> {
        let private = [
            V::VMCS_GUEST_LINK_POINTER as u32,
            V::VMCS_GUEST_IA32_PAT as u32,
        ];
        let mut candidates = vmcs_candidates();
        candidates.extend(private);
        candidates.sort_unstable();
        if self
            .profile
            .fields
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
            || self
                .profile
                .fields
                .iter()
                .any(|id| !candidates.contains(id))
            || candidates
                .iter()
                .any(|id| !optional_field(*id) && !self.profile.fields.contains(id))
        {
            return Err(invalid(
                "legacy SDK VMCS field schema is incomplete or unknown",
            ));
        }
        bank(&self.vmcs, &self.profile.fields)?;
        if self.vmcs(private[0])? != u64::MAX
            || !crate::isa::x86_64::execute::system::is_valid_pat(self.vmcs(private[1])?)
            || self.emulator.pat != crate::isa::x86_64::execute::system::IA32_PAT_RESET
        {
            return Err(invalid("legacy fixed-PAT producer state is inconsistent"));
        }
        // The old producer exposed a fixed reset PAT and ignored guest PAT
        // writes. Preserve that architectural value, not its opaque SDK slot.
        self.profile.fields.retain(|id| !private.contains(id));
        self.vmcs.retain(|field| !private.contains(&field.id));
        Ok(())
    }
}

fn encode_projection(public: &X86_64CpuState, emulator: &EmulatorState) -> Result<Vec<u8>> {
    crate::codec::serialize_limited(&(public, emulator), 16 * 1024).map_err(invalid)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct GlobalContext {
    /// The version tag selects geometry without changing the historical body.
    #[serde(skip)]
    pub configured_topology: bool,
    pub cpus: u8,
    pub ram_size: u64,
    pub regions: Vec<(u64, u64)>,
    pub fixed_holes: Vec<(u64, u64)>,
    pub pending_irqs: Vec<u32>,
    pub resume_clock: Option<u64>,
    pub anchor: u64,
}
impl GlobalContext {
    /// Historical detached assertions lack the line/deassertion history needed
    /// to reconstruct the bus-owned controller. Empty legacy records retain
    /// their exact wire representation and need no source reconstruction.
    pub(crate) fn require_controller_owned_irqs(&self) -> Result<()> {
        if !self.pending_irqs.is_empty() {
            return Err(invalid(
                "detached legacy IRQ assertions cannot reconstruct controller source state",
            ));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.cpus == 0
            || self.ram_size == 0
            || self.regions.is_empty()
            || self.regions.len() > 4096
            || self.fixed_holes.len() > 4096
        {
            return Err(invalid("invalid shared topology or mapping inventory"));
        }
        for spans in [&self.regions, &self.fixed_holes] {
            let mut end = None;
            for &(start, size) in spans {
                let next = start
                    .checked_add(size)
                    .filter(|_| size != 0)
                    .ok_or_else(|| invalid("shared physical span wraps or is empty"))?;
                if end.is_some_and(|end| start < end) {
                    return Err(invalid("shared physical spans overlap or are unordered"));
                }
                end = Some(next);
            }
        }
        let mut unique = std::collections::BTreeSet::new();
        if self.pending_irqs.iter().any(|irq| !unique.insert(*irq)) {
            return Err(invalid("duplicate queued native IRQ source"));
        }
        Ok(())
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut raw = if self.configured_topology {
            TOPOLOGY_VM_TAG.to_vec()
        } else {
            VM_TAG.to_vec()
        };
        raw.extend(crate::codec::serialize_limited(self, VM_LIMIT).map_err(invalid)?);
        Ok(raw)
    }
    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() > VM_LIMIT + VM_TAG.len() {
            return Err(invalid("VM record exceeds its byte limit"));
        }
        let (raw, legacy, configured_topology) =
            if let Some(raw) = raw.strip_prefix(TOPOLOGY_VM_TAG) {
                (raw, false, true)
            } else if let Some(raw) = raw.strip_prefix(VM_TAG) {
                (raw, false, false)
            } else if let Some(raw) = raw.strip_prefix(LEGACY_VM_TAG) {
                (raw, true, false)
            } else {
                return Err(invalid("unknown VM producer/version"));
            };
        let mut context: Self =
            crate::codec::deserialize_limited::<_, VM_LIMIT>(raw).map_err(invalid)?;
        context.configured_topology = configured_topology;
        context.validate()?;
        if legacy && context.ram_size > crate::machine::pc::ram::LOW_END {
            return Err(invalid("legacy flat RAM crosses the PC device window"));
        }
        Ok(context)
    }
}

pub(crate) fn register_ids() -> Vec<u32> {
    use R::*;
    [
        HV_X86_RIP,
        HV_X86_RFLAGS,
        HV_X86_RAX,
        HV_X86_RCX,
        HV_X86_RDX,
        HV_X86_RBX,
        HV_X86_RSI,
        HV_X86_RDI,
        HV_X86_RSP,
        HV_X86_RBP,
        HV_X86_R8,
        HV_X86_R9,
        HV_X86_R10,
        HV_X86_R11,
        HV_X86_R12,
        HV_X86_R13,
        HV_X86_R14,
        HV_X86_R15,
        HV_X86_CR2,
        HV_X86_DR0,
        HV_X86_DR1,
        HV_X86_DR2,
        HV_X86_DR3,
        HV_X86_DR6,
        HV_X86_XCR0,
    ]
    .into_iter()
    .map(|register| register as u32)
    .collect()
}
pub(crate) fn policy_fields() -> Vec<u32> {
    use V::*;
    [
        VMCS_CTRL_PIN_BASED,
        VMCS_CTRL_CPU_BASED,
        VMCS_CTRL_CPU_BASED2,
        VMCS_CTRL_VMENTRY_CONTROLS,
        VMCS_CTRL_EXC_BITMAP,
        VMCS_CTRL_CR0_MASK,
        VMCS_CTRL_CR4_MASK,
    ]
    .into_iter()
    .map(|field| field as u32)
    .collect::<std::collections::BTreeSet<_>>()
    .into_iter()
    .collect()
}
pub(crate) fn optional_field(id: u32) -> bool {
    id == V::VMCS_GUEST_SMBASE as u32 || id == V::VMCS_GUEST_IA32_PERF_GLOBAL_CTRL as u32
}

pub(crate) fn vmcs_candidates() -> Vec<u32> {
    use V::*;
    [
        VMCS_GUEST_ES_SELECTOR,
        VMCS_GUEST_CS_SELECTOR,
        VMCS_GUEST_SS_SELECTOR,
        VMCS_GUEST_DS_SELECTOR,
        VMCS_GUEST_FS_SELECTOR,
        VMCS_GUEST_GS_SELECTOR,
        VMCS_GUEST_LDTR_SELECTOR,
        VMCS_GUEST_TR_SELECTOR,
        VMCS_GUEST_IA32_DEBUGCTL,
        VMCS_GUEST_IA32_EFER,
        VMCS_GUEST_IA32_PERF_GLOBAL_CTRL,
        VMCS_GUEST_PDPTE0,
        VMCS_GUEST_PDPTE1,
        VMCS_GUEST_PDPTE2,
        VMCS_GUEST_PDPTE3,
        VMCS_GUEST_ES_LIMIT,
        VMCS_GUEST_CS_LIMIT,
        VMCS_GUEST_SS_LIMIT,
        VMCS_GUEST_DS_LIMIT,
        VMCS_GUEST_FS_LIMIT,
        VMCS_GUEST_GS_LIMIT,
        VMCS_GUEST_LDTR_LIMIT,
        VMCS_GUEST_TR_LIMIT,
        VMCS_GUEST_GDTR_LIMIT,
        VMCS_GUEST_IDTR_LIMIT,
        VMCS_GUEST_ES_ACCESS_RIGHTS,
        VMCS_GUEST_CS_ACCESS_RIGHTS,
        VMCS_GUEST_SS_ACCESS_RIGHTS,
        VMCS_GUEST_DS_ACCESS_RIGHTS,
        VMCS_GUEST_FS_ACCESS_RIGHTS,
        VMCS_GUEST_GS_ACCESS_RIGHTS,
        VMCS_GUEST_LDTR_ACCESS_RIGHTS,
        VMCS_GUEST_TR_ACCESS_RIGHTS,
        VMCS_GUEST_INTERRUPTIBILITY_STATE,
        VMCS_GUEST_ACTIVITY_STATE,
        VMCS_GUEST_SMBASE,
        VMCS_GUEST_IA32_SYSENTER_CS,
        VMCS_GUEST_CR0,
        VMCS_GUEST_CR3,
        VMCS_GUEST_CR4,
        VMCS_GUEST_ES_BASE,
        VMCS_GUEST_CS_BASE,
        VMCS_GUEST_SS_BASE,
        VMCS_GUEST_DS_BASE,
        VMCS_GUEST_FS_BASE,
        VMCS_GUEST_GS_BASE,
        VMCS_GUEST_LDTR_BASE,
        VMCS_GUEST_TR_BASE,
        VMCS_GUEST_GDTR_BASE,
        VMCS_GUEST_IDTR_BASE,
        VMCS_GUEST_DR7,
        VMCS_GUEST_PENDING_DBG_EXCEPTIONS,
        VMCS_GUEST_IA32_SYSENTER_ESP,
        VMCS_GUEST_IA32_SYSENTER_EIP,
        VMCS_CTRL_VMENTRY_CONTROLS,
        VMCS_CTRL_VMENTRY_IRQ_INFO,
        VMCS_CTRL_VMENTRY_EXCEPTION_ERROR,
        VMCS_CTRL_VMENTRY_INSTRUCTION_LENGTH,
        VMCS_CTRL_PIN_BASED,
        VMCS_CTRL_CPU_BASED,
        VMCS_CTRL_CPU_BASED2,
        VMCS_CTRL_EXC_BITMAP,
        VMCS_CTRL_CR0_MASK,
        VMCS_CTRL_CR4_MASK,
        VMCS_CTRL_CR0_SHADOW,
        VMCS_CTRL_CR4_SHADOW,
    ]
    .into_iter()
    .map(|field| field as u32)
    .collect::<std::collections::BTreeSet<_>>()
    .into_iter()
    .collect()
}
