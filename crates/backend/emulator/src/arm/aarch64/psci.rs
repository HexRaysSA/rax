//! PSCI 1.1 calls for the software AArch64 virtual platform.
use super::Aarch64Vcpu;
use super::cluster::PsciResume;
use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_model_arm::common::cpu::ArmCpu;

fn entry_state(caller: u64, raw_entry: u64) -> (u64, u64) {
    if caller & 16 != 0 {
        let mode = if caller & 31 == 0x1a { 0x1a } else { 0x13 };
        let pstate = 0x1c0 | mode | (caller & (1 << 9)) | ((raw_entry & 1) << 5);
        (raw_entry & !1, pstate)
    } else {
        (raw_entry, 0x3c1 | (caller & 0xc))
    }
}

impl Aarch64Vcpu {
    pub(super) fn handle_psci(&mut self, immediate: u16) -> Result<Option<VcpuExit>> {
        if immediate != 0 {
            return Ok(Some(VcpuExit::Unknown(format!(
                "unsupported firmware call immediate {immediate:#x}"
            ))));
        }
        const VERSION: u32 = 0x8400_0000;
        const CPU_SUSPEND32: u32 = 0x8400_0001;
        const CPU_SUSPEND64: u32 = 0xc400_0001;
        // Original format (DEN0022D 5.4.2.1), power level 0 and StateID 0.
        const CORE_STANDBY: u32 = 0;
        const CORE_POWERDOWN: u32 = 1 << 16;
        const CPU_OFF: u32 = 0x8400_0002;
        const CPU_ON32: u32 = 0x8400_0003;
        const CPU_ON64: u32 = 0xc400_0003;
        const AFFINITY32: u32 = 0x8400_0004;
        const AFFINITY64: u32 = 0xc400_0004;
        const MIGRATE_TYPE: u32 = 0x8400_0006;
        const SYSTEM_OFF: u32 = 0x8400_0008;
        const SYSTEM_RESET: u32 = 0x8400_0009;
        const FEATURES: u32 = 0x8400_000a;
        let function = self.cpu.get_gpr(0) as u32;
        // DEN0022D5.2.1: every SMC64/HVC64 call from AArch32 returns
        // NOT_SUPPORTED, including AFFINITY_INFO and unknown functions.
        if self.cpu.pstate_bits() & 16 != 0 && function & (1 << 30) != 0 {
            self.cpu.set_gpr(0, u64::MAX);
            return Ok(None);
        }
        let argument = |index| {
            let value = self.cpu.get_gpr(index);
            if function & (1 << 30) != 0 {
                value
            } else {
                u64::from(value as u32)
            }
        };
        let result: i32 = match function {
            VERSION => 0x0001_0001,
            MIGRATE_TYPE => 2,
            SYSTEM_OFF | SYSTEM_RESET => {
                self.publish_terminal_exit()?;
                return Ok(Some(VcpuExit::Shutdown));
            }
            FEATURES => {
                let queried = argument(1) as u32;
                match queried {
                    VERSION | MIGRATE_TYPE | SYSTEM_OFF | SYSTEM_RESET | FEATURES => 0,
                    CPU_SUSPEND32 | CPU_SUSPEND64 | CPU_OFF | CPU_ON32 | CPU_ON64 | AFFINITY32
                    | AFFINITY64
                        if self.cluster.is_some() =>
                    {
                        0
                    }
                    _ => -1,
                }
            }
            CPU_SUSPEND32 | CPU_SUSPEND64 => {
                if let Some(cluster) = &self.cluster {
                    match argument(1) as u32 {
                        CORE_STANDBY => {
                            self.cpu.set_gpr(0, 0);
                            self.cpu.enter_psci_standby();
                            return Ok(Some(VcpuExit::Hlt));
                        }
                        CORE_POWERDOWN => {
                            let (entry, pstate) = entry_state(self.cpu.pstate_bits(), argument(2));
                            if !cluster.valid_start_address(&self.physical_memory, entry, pstate) {
                                -9
                            } else {
                                cluster.suspend_cpu(
                                    self.id,
                                    PsciResume {
                                        entry,
                                        pstate,
                                        context: argument(3),
                                        big_endian: self.cpu.psci_a64_big_endian(),
                                    },
                                )?;
                                return Ok(Some(VcpuExit::Hlt));
                            }
                        }
                        _ => -2,
                    }
                } else {
                    -1
                }
            }
            CPU_ON32 | CPU_ON64 => {
                if let Some(cluster) = &self.cluster {
                    let (entry, pstate) = entry_state(self.cpu.pstate_bits(), argument(2));
                    if !cluster.valid_start_address(&self.physical_memory, entry, pstate) {
                        -9
                    } else {
                        cluster.request_on(argument(1), entry, argument(3), pstate)?
                    }
                } else {
                    -3
                }
            }
            CPU_OFF => {
                if let Some(cluster) = &self.cluster {
                    cluster.request_off(self.id)?;
                    self.powered_off = true;
                    return Ok(Some(VcpuExit::Hlt));
                }
                -1
            }
            AFFINITY32 | AFFINITY64 => match &self.cluster {
                Some(cluster) => cluster.affinity_info(argument(1), argument(2) as u32)?,
                None => -1,
            },
            _ => -1,
        };
        // PSCI errors are signed int32 values. Preserve the adapter's existing
        // sign-extended representation; callers consume the defined low32 bits.
        self.cpu.set_gpr(0, i64::from(result) as u64);
        Ok(None)
    }
}
