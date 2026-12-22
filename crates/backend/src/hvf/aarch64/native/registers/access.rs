//! Owner-thread register accessors and trapped system register instructions.

use tracing::debug;

use crate::hvf::aarch64::native::bindings::{
    HV_REG_PC, HV_SUCCESS, hv_error_string, hv_reg_t, hv_simd_fp_reg_t, hv_simd_fp_uchar16_t,
    hv_sys_reg_t, hv_vcpu_exit_exception, hv_vcpu_get_reg, hv_vcpu_get_simd_fp_reg,
    hv_vcpu_get_sys_reg, hv_vcpu_set_reg, hv_vcpu_set_simd_fp_reg, hv_vcpu_set_sys_reg, hv_vcpu_t,
};
use crate::hvf::aarch64::native::{HvfArm64Core, NativeVmLifetime};
use rax_core::{Error, Result};

impl HvfArm64Core {
    /// Read a general-purpose register
    pub(in crate::hvf::aarch64::native) fn read_gpr(&self, reg: hv_reg_t) -> Result<u64> {
        let mut value: u64 = 0;
        let ret = unsafe { hv_vcpu_get_reg(self.vcpu, reg, &mut value) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to read register {}: {}",
                reg,
                hv_error_string(ret)
            )));
        }
        Ok(value)
    }

    /// Write a general-purpose register.
    pub(in crate::hvf::aarch64::native) fn write_gpr(
        &self,
        reg: hv_reg_t,
        value: u64,
    ) -> Result<()> {
        Self::write_gpr_for(&self._vm, self.id, self.vcpu, reg, value)
    }

    // Separate scalar SDK identity from the retained transaction's field borrow.
    pub(in crate::hvf::aarch64::native) fn write_gpr_for(
        _lifetime: &NativeVmLifetime,
        _id: u32,
        vcpu: hv_vcpu_t,
        reg: hv_reg_t,
        value: u64,
    ) -> Result<()> {
        #[cfg(any(test, feature = "test-instrumentation"))]
        {
            let mut failures = _lifetime.test_gpr_failures.lock().unwrap();
            if let Some((selected, remaining)) = failures.get_mut(&_id) {
                if *selected == reg && *remaining != 0 {
                    *remaining -= 1;
                    return Err(Error::Emulator("injected native GPR write failure".into()));
                }
            }
        }
        // SAFETY: the permanent owner supplies its retained live SDK handle;
        // the enclosing request excludes entry/publication and these scalar
        // arguments contain no borrowed FFI storage.
        let ret = unsafe { hv_vcpu_set_reg(vcpu, reg, value) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to write register {}: {}",
                reg,
                hv_error_string(ret)
            )));
        }
        #[cfg(any(test, feature = "test-instrumentation"))]
        {
            // Exercise a writer that publishes its architectural value before
            // reporting failure. The real SDK setter above already succeeded;
            // this is a test-wrapper fault, not an actual SDK error status.
            let mut failures = _lifetime.test_gpr_after_failures.lock().unwrap();
            if let Some((selected, remaining)) = failures.get_mut(&_id) {
                if *selected == reg && *remaining != 0 {
                    *remaining -= 1;
                    return Err(Error::Emulator(
                        "injected native GPR write failure after mutation".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Read a system register
    pub(in crate::hvf::aarch64::native) fn read_sys_reg(&self, reg: hv_sys_reg_t) -> Result<u64> {
        let mut value: u64 = 0;
        let ret = unsafe { hv_vcpu_get_sys_reg(self.vcpu, reg, &mut value) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to read system register {:#x}: {}",
                reg,
                hv_error_string(ret)
            )));
        }
        Ok(value)
    }

    /// Write a system register
    pub(in crate::hvf::aarch64::native) fn write_sys_reg(
        &self,
        reg: hv_sys_reg_t,
        value: u64,
    ) -> Result<()> {
        let ret = unsafe { hv_vcpu_set_sys_reg(self.vcpu, reg, value) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to write system register {:#x}: {}",
                reg,
                hv_error_string(ret)
            )));
        }
        Ok(())
    }

    /// Read a SIMD/FP register
    pub(super) fn read_simd_reg(&self, reg: hv_simd_fp_reg_t) -> Result<[u64; 2]> {
        let mut value = hv_simd_fp_uchar16_t::default();
        let ret = unsafe { hv_vcpu_get_simd_fp_reg(self.vcpu, reg, &mut value) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to read SIMD register {}: {}",
                reg,
                hv_error_string(ret)
            )));
        }
        Ok(value.as_u64_pair())
    }

    /// Write a SIMD/FP register
    pub(in crate::hvf::aarch64::native) fn write_simd_reg(
        &self,
        reg: hv_simd_fp_reg_t,
        value: [u64; 2],
    ) -> Result<()> {
        let value = hv_simd_fp_uchar16_t::from_u64_pair(value);
        let ret = unsafe { hv_vcpu_set_simd_fp_reg(self.vcpu, reg, value) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to write SIMD register {}: {}",
                reg,
                hv_error_string(ret)
            )));
        }
        Ok(())
    }

    /// Advance PC past the current instruction
    pub(in crate::hvf::aarch64::native) fn advance_pc(&self, insn_len: u64) -> Result<()> {
        let pc = self.read_gpr(HV_REG_PC)?;
        self.write_gpr(HV_REG_PC, pc.wrapping_add(insn_len))
    }

    /// RAZ/WI emulation for system registers HVF traps instead of handling
    /// (PMU, OS lock, implementation-defined). Reads return 0, writes are
    /// dropped.
    pub(in crate::hvf::aarch64::native) fn handle_sysreg_trap(
        &mut self,
        exc: &hv_vcpu_exit_exception,
    ) -> Result<()> {
        let iss = exc.iss();
        let is_read = iss & 1 != 0;
        let rt = (iss >> 5) & 0x1F;
        debug!(
            syndrome = format!("{:#x}", exc.syndrome),
            is_read, rt, "Trapped system register access (RAZ/WI)"
        );
        if is_read && rt < 31 {
            self.write_gpr(rt, 0)?;
        }
        self.advance_pc(4)
    }
}
