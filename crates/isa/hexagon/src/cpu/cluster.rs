//! Serial issue on a shared processor. A packet takes its translation
//! snapshot and updates the shared file under the same lock. Suspension
//! releases the lock, retaining the already admitted private operands.
use super::*;
use rax_model_hexagon::HexagonCore as SharedCore;

/// A Monitor core that can create execution contexts on the shared processor.
#[derive(Clone, Debug)]
pub struct HexagonCore(SharedCore);

impl From<SharedCore> for HexagonCore {
    fn from(core: SharedCore) -> Self {
        Self(core)
    }
}

/// A SMIR context joins the same processor through the shared model.
impl From<HexagonCore> for SharedCore {
    fn from(core: HexagonCore) -> Self {
        core.0
    }
}

impl std::ops::Deref for HexagonCore {
    type Target = SharedCore;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl HexagonCore {
    pub fn new(isa: HexagonIsa, count: u8) -> Result<Self> {
        SharedCore::new(isa, count).map(Self)
    }

    pub fn maximum_threads(isa: HexagonIsa) -> u8 {
        SharedCore::maximum_threads(isa)
    }

    pub fn thread_count(&self) -> u8 {
        self.0.thread_count()
    }

    pub fn hardware(&self, id: u32) -> Result<Box<rax_model_hexagon::HexagonHardware>> {
        self.0.hardware(id)
    }

    pub(super) fn detached(&self, local: &rax_model_hexagon::HexagonHardware) -> Result<Self> {
        self.0.detached(local).map(Self)
    }

    /// Create a Monitor thread. The caller supplies one shared RAM map,
    /// and one distinct identifier in 0..thread_count() per context.
    /// A missing board VTCM bank is allocated once for the core. Map the
    /// entire bank in the supplied RAM to inspect it or snapshot it externally.
    /// A partial mapping is rejected.
    pub fn vcpu(
        &self,
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        endian: Endianness,
    ) -> Result<HexagonVcpu> {
        let hardware = self.hardware(id)?;
        let bus = self.bind_vcpu(id, &mem, endian)?;
        let mut cpu = HexagonVcpu::new(id, bus, self.isa, endian);
        cpu.hardware = Some(hardware);
        if self.thread_count() > 1 {
            cpu.core = Some(self.clone());
        }
        Ok(cpu)
    }
}

impl HexagonVcpu {
    pub(crate) fn issued_hardware(&self) -> Option<&crate::HexagonHardware> {
        self.effects.issued.as_deref().or_else(|| self.hardware())
    }

    pub(super) fn coherent_hardware(&self) -> Result<Option<Box<crate::HexagonHardware>>> {
        let Some(core) = &self.core else {
            return Ok(None);
        };
        let mut hw = self.hardware.clone().expect("Monitor thread");
        hw.import_global(&**core.try_lock()?);
        Ok(Some(hw))
    }

    /// Current system state, including peer updates since the last packet.
    /// Fails if a concurrent publication prevents a coherent read.
    pub fn hardware_snapshot(&self) -> Result<Option<Box<crate::HexagonHardware>>> {
        if self.core.is_some() {
            self.coherent_hardware()
        } else {
            Ok(self.hardware.clone())
        }
    }

    pub(super) fn seed_hardware_state(&mut self, regs: &HexagonRegisters) -> Result<()> {
        if let Some(core) = &self.core {
            let index = self.hardware().expect("Monitor thread").vector_index();
            let mut shared = core.try_lock()?;
            shared.seed_clocks(&regs.c);
            shared.seed_vectors(index, regs);
        }
        if let Some(hw) = self.hardware.as_deref_mut() {
            hw.seed_clocks(&regs.c);
            hw.seed_vectors(hw.vector_index(), regs);
        }
        Ok(())
    }

    /// The caller can read or mutate the system file. Only a fresh
    /// instruction or an explicit host event consumes pending redirects.
    pub(super) fn at_core_boundary<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> T,
    ) -> Result<T> {
        let Some(core) = self.core.clone().filter(|_| !self.holds_core) else {
            return Ok(operation(self));
        };
        let mut global = core.lock()?;
        self.enter_core(&global);
        let result = operation(self);
        self.leave_core(&mut global);
        Ok(result)
    }

    /// Take over what the peers have changed.
    fn enter_core(&mut self, global: &crate::HexagonHardware) {
        let local = self.hardware.as_deref_mut().expect("Monitor thread");
        local.import_global(global);
        if self.effects.initial.is_none() {
            local.project_clocks(&mut self.regs.c);
            if let Some(target) = local.pending_target(self.regs.pc()) {
                self.monitor.clear();
                self.regs.set_pc(target);
            }
            local.select_vectors(local.vector_index(), &mut self.regs);
        }
    }

    fn leave_core(&mut self, global: &mut crate::HexagonHardware) {
        if self.effects.initial.is_some() && self.effects.issued.is_none() {
            self.effects.issued = self.hardware.clone();
        }
        global.import_global(self.hardware().expect("Monitor thread"));
    }

    /// Whether other threads of the processor can issue packets.
    pub(crate) fn shares_core(&self) -> bool {
        self.core.is_some()
    }

    /// Issue a run of packets while all peers stay at their packet
    /// boundaries. This is one of the orders in which the processor can
    /// interleave its threads. The operation also gets the state that the
    /// execution engine keeps for the core.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn hold_core<G: Default + Send + 'static, T>(
        &mut self,
        operation: impl FnOnce(&mut Self, &mut G) -> T,
    ) -> Result<T> {
        let core = self.core.clone().expect("thread of a shared processor");
        let mut global = core.lock()?;
        let mut group = (global.engine.take())
            .and_then(|engine| engine.downcast::<G>().ok())
            .unwrap_or_default();
        self.enter_core(&global);
        self.holds_core = true;
        let result = operation(self, &mut group);
        self.holds_core = false;
        self.leave_core(&mut global);
        global.engine = Some(group);
        drop(global);
        core.give_way();
        Ok(result)
    }

    pub(super) fn step_hardware(&mut self) -> Result<Option<VcpuExit>> {
        self.at_core_boundary(Self::step_hardware_local)?
    }
}
