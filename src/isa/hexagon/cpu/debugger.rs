//! Host-owned Hexagon debugger state. Nothing here is copied from guest RAM
//! or imported from a snapshot. Enabled BRKPT stops after the solo packet.
use super::*;

#[derive(Clone, Default)]
pub(super) struct DebugState {
    isdb: bool,
    pub(super) trace: crate::isa::hexagon::HexagonTracePorts,
    #[cfg(feature = "debug")]
    pub(super) attached: bool,
    #[cfg(feature = "debug")]
    pub(super) stepping: bool,
    #[cfg(feature = "debug")]
    pub(super) breakpoints: std::collections::BTreeSet<u32>,
}

impl HexagonVcpu {
    /// Connect external trace destinations and set this thread's ETM permission.
    pub fn set_trace_ports(&mut self, ports: crate::isa::hexagon::HexagonTracePorts) {
        self.debugger.trace = ports;
    }

    /// Enable the on-chip debugger handoff independently of the GDB frontend.
    /// Calling run or step after the debug exit resumes at the following packet.
    pub fn set_isdb_enabled(&mut self, enabled: bool) {
        self.debugger.isdb = enabled;
    }

    pub fn isdb_enabled(&self) -> bool {
        #[cfg(feature = "debug")]
        if self.debugger.attached {
            return true;
        }
        self.debugger.isdb
    }
}

impl DebugState {
    pub(super) fn stop(&self, _address: u32) -> VcpuExit {
        #[cfg(feature = "debug")]
        if self.attached {
            return VcpuExit::GdbBreakpoint {
                addr: u64::from(_address),
            };
        }
        VcpuExit::Debug
    }
}

#[cfg(feature = "debug")]
impl DebugState {
    pub(super) fn address(address: u64) -> Result<u32> {
        if address > u64::from(u32::MAX) || address & 3 != 0 {
            return Err(Error::InvalidConfig(format!(
                "unaligned or out-of-range Hexagon packet breakpoint {address:#x}"
            )));
        }
        Ok(address as u32)
    }

    pub(super) fn controls(&self) -> crate::vm::vcpu::DebuggerControls {
        crate::vm::vcpu::DebuggerControls {
            active: self.attached,
            single_step: self.stepping,
            breakpoints: self.breakpoints.iter().copied().map(u64::from).collect(),
        }
    }

    pub(super) fn bind(&mut self, controls: &crate::vm::vcpu::DebuggerControls) -> Result<()> {
        let breakpoints = controls
            .breakpoints
            .iter()
            .copied()
            .map(Self::address)
            .collect::<Result<_>>()?;
        self.attached = controls.active;
        self.stepping = controls.single_step;
        self.breakpoints = breakpoints;
        Ok(())
    }
}
